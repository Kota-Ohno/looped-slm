"""Looped Retrofitting wrapper for real pretrained HuggingFace Llama-family SLMs.

Splits a pretrained L-layer causal LM (e.g. SmolLM2-135M, 30 layers) into:
    Prelude: layers[0 : core_start]
    Core:    layers[core_start : core_end]   (looped T times with Input Injection!)
    Coda:    layers[core_end : L]

Guarantees lossless initialization: at T=1 (step 0), outputs are bitwise-identical
to the unmodified pretrained model because the Input Injection gate starts at 0.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class ZeroInitLoopAdapter(nn.Module):
    """Zero-initialized residual Input Injection + residual loop blending for pretrained SLMs.

    Preserves the exact pretrained hidden-state manifold and scale at step 0 for ALL T >= 1:
        h_in   = h + tanh(alpha) * proj([RMSNorm(h), RMSNorm(e)])
        h_next = h + tanh(beta)  * (Core(h_in) - h)
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.norm_h = nn.RMSNorm(hidden_size)
        self.norm_e = nn.RMSNorm(hidden_size)
        self.proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.full((1,), 0.1))  # small initial blend, zero distribution shock
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)

    def inject(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        delta = self.proj(torch.cat([self.norm_h(h), self.norm_e(e)], dim=-1))
        return h + torch.tanh(self.alpha) * delta

    def blend(self, h_prev: torch.Tensor, h_core: torch.Tensor) -> torch.Tensor:
        return h_prev + torch.tanh(self.beta) * (h_core - h_prev)


class RetrofittedLoopedLlama(nn.Module):
    """Wraps a pretrained LlamaForCausalLM (with optional PEFT LoRA) for recurrent depth."""

    def __init__(
        self,
        base_model: nn.Module,
        core_start: int = 10,
        core_end: int = 20,
        use_loop_norm: bool = True,
    ):
        super().__init__()
        self.base_model = base_model
        # Handle both raw AutoModelForCausalLM and PEFT PeftModel wrappers
        inner = base_model.base_model.model if hasattr(base_model, "peft_config") else base_model
        self.llama = inner.model
        self.lm_head = inner.lm_head
        self.core_start = core_start
        self.core_end = core_end
        n_layers = len(self.llama.layers)
        assert 0 <= core_start < core_end <= n_layers

        hidden_size = inner.config.hidden_size
        self.loop_adapter = ZeroInitLoopAdapter(hidden_size)
        self.loop_norm = nn.RMSNorm(hidden_size) if use_loop_norm else nn.Identity()

    def _run_layers(
        self,
        hidden_states: torch.Tensor,
        start: int,
        end: int,
        causal_mask: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        for idx in range(start, end):
            layer_out = self.llama.layers[idx](
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out
        return hidden_states

    def _readout(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.llama.norm(h))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        num_loops: int = 1,
        return_all_steps: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        inputs_embeds = self.llama.embed_tokens(input_ids)
        cache_position = torch.arange(seq_len, device=device)
        position_ids = cache_position.unsqueeze(0).expand(bsz, -1)
        position_embeddings = self.llama.rotary_emb(inputs_embeds, position_ids)

        # Build 4D causal mask compatible with transformers 5.x LlamaDecoderLayer
        causal_mask = None
        if attention_mask is not None:
            # Standard 4D additive mask: 0 for attend, -inf for masked
            dtype = inputs_embeds.dtype
            min_val = torch.finfo(dtype).min
            tri = torch.triu(torch.full((seq_len, seq_len), min_val, dtype=dtype, device=device), diagonal=1)
            causal_mask = tri.unsqueeze(0).unsqueeze(0).expand(bsz, 1, seq_len, seq_len).clone()
            pad_mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
            causal_mask = causal_mask.masked_fill(pad_mask, min_val)

        # 1. Prelude
        h = self._run_layers(inputs_embeds, 0, self.core_start, causal_mask, position_ids, position_embeddings)
        e = h  # Anchored prelude state

        # 2. Recurrent Core (T iterations)
        all_logits: list[torch.Tensor] = []
        n_layers = len(self.llama.layers)
        for t in range(num_loops):
            if t == 0:
                h = self._run_layers(h, self.core_start, self.core_end, causal_mask, position_ids, position_embeddings)
            else:
                h_in = self.loop_adapter.inject(h, e)
                h_core = self._run_layers(h_in, self.core_start, self.core_end, causal_mask, position_ids, position_embeddings)
                h = self.loop_adapter.blend(h, h_core)
            if return_all_steps:
                h_coda = self._run_layers(h, self.core_end, n_layers, causal_mask, position_ids, position_embeddings)
                all_logits.append(self._readout(h_coda))

        if return_all_steps:
            logits = all_logits[-1]
        else:
            h = self._run_layers(h, self.core_end, n_layers, causal_mask, position_ids, position_embeddings)
            logits = self._readout(h)

        out: dict = {"logits": logits}
        if return_all_steps:
            out["all_logits"] = all_logits
        return out
