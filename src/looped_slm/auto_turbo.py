"""Milestone 3: Auto-Turbo LM (Self-Routing Zero-Forgetting Thinking Turbo).

Adds two ultra-lightweight decision mechanisms on top of `ZeroForgettingTurboLM`:
1. `TurboEntryRouter`: inspects the unmodified Pass-0 hidden state `h_0` at the
   query token (zero extra forward pass!) and predicts `p_turbo in [0, 1]`.
   - If `p_turbo < router_thresh`: exits immediately at `T=1` with **bitwise
     0.000000 identical output to the unmodified pretrained LLM**!
   - If `p_turbo >= router_thresh`: activates Turbo loops `t = 1 .. max_loops - 1`.
2. Dynamic Per-Step Halting: once Turbo is ON, exits early as soon as the latent
   prediction stabilizes with high confidence (`pred_t == pred_{t-1}` and
   `conf_t >= conf_thresh`), allocating deeper loops automatically to harder
   queries while keeping easy queries fast.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .turbo import ZeroForgettingTurboLM


class TurboEntryRouter(nn.Module):
    """Tiny 2-layer MLP reading frozen Pass-0 hidden state h_0 -> p_turbo."""

    def __init__(self, hidden_size: int, bottleneck: int = 64):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, bottleneck)
        self.fc2 = nn.Linear(bottleneck, 1)

    def forward(self, h0_query: torch.Tensor) -> torch.Tensor:
        # h0_query: (B, hidden_size) -> logits (B,)
        x = F.silu(self.fc1(self.norm(h0_query.float())))
        return self.fc2(x).squeeze(-1)


class AutoTurboLM(nn.Module):
    """Zero-Forgetting Auto-Turbo wrapper around `ZeroForgettingTurboLM`."""

    def __init__(self, turbo_lm: ZeroForgettingTurboLM, router_bottleneck: int = 64):
        super().__init__()
        self.turbo_lm = turbo_lm
        hidden_size = turbo_lm.backbone.config.hidden_size
        self.entry_router = TurboEntryRouter(hidden_size, bottleneck=router_bottleneck)

    @torch.no_grad()
    def extract_pass0_state(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        query_pos: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, tuple]:
        """Run Pass 0 (unmodified frozen base) once and return (h0_query, e, h0, target_rms, causal_mask, pos_ids, pos_emb)."""
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        lm = self.turbo_lm

        with lm._adapter_off():
            inputs_embeds = lm.backbone.embed_tokens(input_ids)
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
            position_embeddings = lm.backbone.rotary_emb(inputs_embeds, position_ids)
            causal_mask = lm._build_4d_causal_mask(attention_mask, seq_len, bsz, inputs_embeds.dtype, device)

            e = lm._run_layers(inputs_embeds, 0, lm.core_start, causal_mask, position_ids, position_embeddings)
            h0 = lm._run_layers(e, lm.core_start, lm.core_end, causal_mask, position_ids, position_embeddings)
            target_rms = h0.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6).detach()

        if query_pos is None:
            if attention_mask is not None:
                query_pos = attention_mask.sum(dim=1) - 1
            else:
                query_pos = torch.full((bsz,), seq_len - 1, dtype=torch.long, device=device)

        bi = torch.arange(bsz, device=device)
        h0_query = h0[bi, query_pos]
        return h0_query, e, h0, target_rms, causal_mask, position_ids, position_embeddings

    @torch.no_grad()
    def infer_single(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_loops: int = 8,
        router_thresh: float = 0.5,
        conf_thresh: float = 0.90,
        patience: int = 1,
        min_turbo_loops: int = 2,
    ) -> dict:
        """Single-query Auto-Turbo inference (batch_size == 1) with true dynamic early exit.

        Returns:
            logits: (1, L, V) output logits
            turbo_activated: bool (False -> exact unmodified base T=1!)
            p_turbo: float router probability
            loops_used: int total passes executed (1 if OFF, else 2..max_loops)
        """
        assert input_ids.size(0) == 1, "infer_single expects batch_size == 1"
        lm = self.turbo_lm
        q_pos = (attention_mask.sum(dim=1) - 1) if attention_mask is not None else torch.tensor([input_ids.size(1) - 1], device=input_ids.device)
        q_idx = int(q_pos[0].item())

        h0_query, e, h, target_rms, causal_mask, position_ids, position_embeddings = self.extract_pass0_state(
            input_ids, attention_mask, q_pos
        )
        p_turbo = float(torch.sigmoid(self.entry_router(h0_query))[0].item())

        # Route 1: Auto-OFF -> unmodified base Coda readout (exact T=1 zero-forgetting!)
        if p_turbo < router_thresh or max_loops <= 1:
            with lm._adapter_off():
                h_coda = lm._run_layers(h, lm.core_end, lm.n_layers, causal_mask, position_ids, position_embeddings)
                logits = lm._readout(h_coda)
            return {
                "logits": logits,
                "turbo_activated": False,
                "p_turbo": p_turbo,
                "loops_used": 1,
            }

        # Route 2: Auto-ON -> dynamic Turbo loops with confidence+stability halting
        prev_pred = -1
        streak = 0
        loops_used = max_loops
        final_logits = None
        use_bf16 = input_ids.device.type == "cuda"

        for t in range(1, max_loops):
            h_prev = h
            with torch.amp.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                h_in = lm.turbo_adapter.inject(h, e)
                h_core = lm._run_layers(h_in, lm.core_start, lm.core_end, causal_mask, position_ids, position_embeddings)
                h = lm.turbo_adapter.blend(h_prev, h_core, target_rms)

                with lm._adapter_off():
                    h_coda = lm._run_layers(h, lm.core_end, lm.n_layers, causal_mask, position_ids, position_embeddings)
                    logits_t = lm._readout(h_coda)
            final_logits = logits_t

            probs = F.softmax(logits_t[0, q_idx].float(), dim=-1)
            conf, pred = probs.max(dim=-1)
            pred_i = int(pred.item())
            conf_f = float(conf.item())

            if pred_i == prev_pred and conf_f >= conf_thresh:
                streak += 1
            else:
                streak = 0
            prev_pred = pred_i

            if (t + 1) >= min_turbo_loops and streak >= patience:
                loops_used = t + 1
                break

        return {
            "logits": final_logits,
            "turbo_activated": True,
            "p_turbo": p_turbo,
            "loops_used": loops_used,
        }
