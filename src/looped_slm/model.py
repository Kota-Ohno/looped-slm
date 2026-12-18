"""Unified Standard and Looped (Recurrent Depth) Transformer Language Model.

Architecture:
    Token Embedding -> Prelude (n_prelude layers) -> e
    Recurrent Core (n_core shared layers, repeated T times with optional Input Injection)
    -> Coda (n_coda layers) -> Final RMSNorm -> LM Head

When `is_looped=False` (or `num_loops=1` and `injection="none"`), this reduces
to a standard decoder-only Transformer with RoPE, RMSNorm, and SwiGLU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


InjectionMode = Literal["none", "add", "gated", "concat_proj"]


@dataclass
class ModelConfig:
    vocab_size: int = 128
    max_seq_len: int = 256
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 688  # ~2.67 * d_model for SwiGLU
    n_prelude: int = 2
    n_core: int = 2
    n_coda: int = 2
    default_loops: int = 1
    injection: InjectionMode = "concat_proj"
    dropout: float = 0.0
    rope_theta: float = 10000.0
    pos_encoding: Literal["learned", "sinusoidal", "rope"] = "learned"
    tie_embeddings: bool = False
    is_causal: bool = True
    pad_id: int = 0
    loop_norm: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def precompute_sinusoidal_pe(max_seq_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(max_seq_len, d_model, dtype=torch.float32)
    position = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe / math.sqrt(d_model)


def precompute_rope_cache(
    max_seq_len: int, head_dim: int, theta: float = 10000.0, device: Optional[torch.device] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(t, freqs)  # (T, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, D)
    seq_len = x.size(2)
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if cos is not None and sin is not None:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal if attn_mask is None else False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.out_proj(attn_out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, attn_mask=attn_mask, is_causal=is_causal)
        x = x + self.ffn(self.norm2(x))
        return x


class InputInjector(nn.Module):
    """Residual-preserving injection of anchored prelude `e` into recurrent state `h`.

    Preserves the identity residual highway at initialization so gradients flow
    cleanly through arbitrarily many recurrent iterations.
    """

    def __init__(self, d_model: int, mode: InjectionMode):
        super().__init__()
        self.mode = mode
        if mode == "concat_proj":
            self.norm_h = RMSNorm(d_model)
            self.norm_e = RMSNorm(d_model)
            self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        elif mode == "gated":
            self.norm_h = RMSNorm(d_model)
            self.norm_e = RMSNorm(d_model)
            self.gate = nn.Linear(2 * d_model, d_model, bias=True)
            self.e_proj = nn.Linear(d_model, d_model, bias=False)
        elif mode == "add":
            self.scale = nn.Parameter(torch.full((d_model,), 0.25))
            self.norm_e = RMSNorm(d_model)
        elif mode == "none":
            pass
        else:
            raise ValueError(f"Unknown injection mode: {mode}")

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        if self.mode == "none":
            return h
        if self.mode == "add":
            return h + self.scale * self.norm_e(e)
        if self.mode == "gated":
            hn, en = self.norm_h(h), self.norm_e(e)
            g = torch.sigmoid(self.gate(torch.cat([hn, en], dim=-1)))
            return h + g * self.e_proj(en)
        if self.mode == "concat_proj":
            hn, en = self.norm_h(h), self.norm_e(e)
            return h + self.proj(torch.cat([hn, en], dim=-1))
        raise RuntimeError(f"Unhandled mode: {self.mode}")


class LoopedTransformerLM(nn.Module):
    """Decoder-only Transformer supporting arbitrary test-time recurrent depth."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model) if cfg.pos_encoding == "learned" else None

        self.prelude = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_prelude)]
        )
        self.core = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_core)]
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_coda)]
        )

        self.injector = InputInjector(cfg.d_model, cfg.injection)
        self.loop_norm = RMSNorm(cfg.d_model) if cfg.loop_norm else nn.Identity()
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("sinusoidal_pe", precompute_sinusoidal_pe(cfg.max_seq_len, cfg.d_model), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=1.0 / math.sqrt(self.cfg.d_model))
        # DeepLoop / GPT-2 residual output scaling: keeps qkv sharp while preventing
        # residual variance explosion across deep recurrent unrolling.
        eff_blocks = max(1, self.cfg.n_prelude + self.cfg.n_core * max(1, self.cfg.default_loops) + self.cfg.n_coda)
        resid_gain = 1.0 / math.sqrt(2.0 * eff_blocks)
        for block in list(self.prelude) + list(self.core) + list(self.coda):
            nn.init.xavier_uniform_(block.attn.out_proj.weight, gain=resid_gain)
            nn.init.xavier_uniform_(block.ffn.w_down.weight, gain=resid_gain)
        if hasattr(self.injector, "proj"):
            nn.init.xavier_uniform_(self.injector.proj.weight, gain=resid_gain)
        if hasattr(self.injector, "e_proj"):
            nn.init.xavier_uniform_(self.injector.e_proj.weight, gain=resid_gain)

    def num_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def _run_core_step(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        is_causal: bool,
    ) -> torch.Tensor:
        cos = self.rope_cos if self.cfg.pos_encoding == "rope" else None
        sin = self.rope_sin if self.cfg.pos_encoding == "rope" else None
        h = self.injector(h, e)
        for block in self.core:
            h = block(h, cos, sin, attn_mask=attn_mask, is_causal=is_causal)
        return self.loop_norm(h)

    def _run_coda(
        self,
        h: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        is_causal: bool,
    ) -> torch.Tensor:
        cos = self.rope_cos if self.cfg.pos_encoding == "rope" else None
        sin = self.rope_sin if self.cfg.pos_encoding == "rope" else None
        for block in self.coda:
            h = block(h, cos, sin, attn_mask=attn_mask, is_causal=is_causal)
        return self.lm_head(self.final_norm(h))

    def forward(
        self,
        input_ids: torch.Tensor,
        num_loops: Optional[int] = None,
        bptt_steps: Optional[int] = None,
        return_all_steps: bool = False,
        return_diagnostics: bool = False,
        pos_offset: int = 0,
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | list[float]]:
        """Forward pass.

        Args:
            input_ids: (B, L) integer token IDs.
            num_loops: number of recurrent core iterations T. Defaults to `cfg.default_loops`.
            bptt_steps: if set and < num_loops, runs the first (num_loops - bptt_steps)
                iterations without gradient tracking (Truncated BPTT).
            return_all_steps: if True, computes coda logits at every loop step 1..T.
            return_diagnostics: if True, records relative state delta ||h_t - h_{t-1}|| / ||h_{t-1}||.
        """
        loops = self.cfg.default_loops if num_loops is None else num_loops
        assert loops >= 1, "num_loops must be >= 1"
        assert input_ids.size(1) + pos_offset <= self.cfg.max_seq_len, (
            f"Sequence length {input_ids.size(1)} + pos_offset {pos_offset} exceeds max_seq_len {self.cfg.max_seq_len}"
        )

        is_causal = self.cfg.is_causal
        attn_mask: Optional[torch.Tensor] = None
        if not is_causal:
            # Bidirectional prefix attention: mask out PAD keys, shape (B, 1, 1, L)
            attn_mask = (input_ids != self.cfg.pad_id).unsqueeze(1).unsqueeze(2)

        cos = self.rope_cos if self.cfg.pos_encoding == "rope" else None
        sin = self.rope_sin if self.cfg.pos_encoding == "rope" else None

        x = self.tok_emb(input_ids)
        if self.pos_emb is not None:
            positions = torch.arange(pos_offset, pos_offset + input_ids.size(1), device=input_ids.device).unsqueeze(0)
            x = x + self.pos_emb(positions)
        elif self.cfg.pos_encoding == "sinusoidal":
            x = x + self.sinusoidal_pe[pos_offset : pos_offset + input_ids.size(1)].unsqueeze(0).to(x.dtype)
        for block in self.prelude:
            x = block(x, cos, sin, attn_mask=attn_mask, is_causal=is_causal)

        e = x  # Anchored prelude representation
        h = x

        detach_until = 0
        if bptt_steps is not None and bptt_steps < loops:
            detach_until = loops - bptt_steps

        all_logits: list[torch.Tensor] = []
        step_deltas: list[float] = []

        for t in range(loops):
            h_prev = h
            if t < detach_until:
                with torch.no_grad():
                    h = self._run_core_step(h, e, attn_mask=attn_mask, is_causal=is_causal)
            else:
                if t == detach_until and detach_until > 0:
                    h = h.detach()
                h = self._run_core_step(h, e, attn_mask=attn_mask, is_causal=is_causal)

            if return_diagnostics:
                with torch.no_grad():
                    diff = (h - h_prev).float().norm(dim=-1)
                    denom = h_prev.float().norm(dim=-1).clamp_min(1e-6)
                    step_deltas.append(float((diff / denom).mean().item()))

            if return_all_steps:
                all_logits.append(self._run_coda(h, attn_mask=attn_mask, is_causal=is_causal))

        logits = all_logits[-1] if return_all_steps else self._run_coda(h, attn_mask=attn_mask, is_causal=is_causal)
        out: dict = {"logits": logits}
        if return_all_steps:
            out["all_logits"] = all_logits
        if return_diagnostics:
            out["step_deltas"] = step_deltas
        return out
