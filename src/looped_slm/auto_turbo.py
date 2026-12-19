"""Milestone 3: Auto-Turbo LM (Self-Routing + Lightweight h_t-only Halting Gate).

Adds two ultra-lightweight (~58K param) decision modules on top of `ZeroForgettingTurboLM`:
1. `TurboEntryRouter`: reads frozen unmodified Pass-0 hidden state `h_0` at the
   query token (zero extra forward pass!) and predicts `p_turbo in [0, 1]`.
   - If `p_turbo < router_thresh`: exits immediately at `T=1` with **bitwise
     0.000000 identical output to the unmodified pretrained LLM**!
2. `TurboHaltingGate`: reads `[RMSNorm(h_t), RMSNorm(h_t - h_{t-1}), rel_delta]`
   directly inside the loop (NO intermediate Coda passes!) and predicts
   `p_halt in [0, 1]`. Coda (`layers[core_end:]` + `lm_head`) runs **ONLY ONCE**
   after the loop exits, eliminating the multi-Coda latency overhead of v1!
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
        x = F.silu(self.fc1(self.norm(h0_query.float())))
        return self.fc2(x).squeeze(-1)


class TurboHaltingGate(nn.Module):
    """Tiny step-invariant 2-layer MLP reading only h_t in latent space -> p_halt.

    Trained strictly on balanced loop steps (T=3, 4) where both converged and
    still-hopping states exist, preventing step-counter shortcuts at T>=5.
    """

    def __init__(self, hidden_size: int, bottleneck: int = 64):
        super().__init__()
        self.norm_h = nn.RMSNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, bottleneck)
        self.fc2 = nn.Linear(bottleneck, 1)

    def forward(self, h_t: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.fc1(self.norm_h(h_t.float())))
        return self.fc2(x).squeeze(-1)


class AutoTurboLM(nn.Module):
    """Zero-Forgetting Auto-Turbo wrapper around `ZeroForgettingTurboLM`."""

    def __init__(self, turbo_lm: ZeroForgettingTurboLM, router_bottleneck: int = 64):
        super().__init__()
        self.turbo_lm = turbo_lm
        hidden_size = turbo_lm.backbone.config.hidden_size
        self.entry_router = TurboEntryRouter(hidden_size, bottleneck=router_bottleneck)
        self.halting_gate = TurboHaltingGate(hidden_size, bottleneck=router_bottleneck)

    @torch.no_grad()
    def extract_pass0_state(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        query_pos: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, tuple]:
        """Run Pass 0 (unmodified frozen base) once and return Pass-0 state + context."""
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
    def extract_turbo_trajectory(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        num_loops: int = 7,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Extract [(h_t_query, h_prev_query) for t in 1..num_loops-1] for training TurboHaltingGate."""
        q_pos = (
            (attention_mask.sum(dim=1) - 1)
            if attention_mask is not None
            else torch.full((input_ids.size(0),), input_ids.size(1) - 1, dtype=torch.long, device=input_ids.device)
        )
        _, e, h, target_rms, causal_mask, position_ids, position_embeddings = self.extract_pass0_state(
            input_ids, attention_mask, q_pos
        )
        lm = self.turbo_lm
        bi = torch.arange(input_ids.size(0), device=input_ids.device)
        use_bf16 = input_ids.device.type == "cuda"
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

        for _ in range(1, num_loops):
            h_prev = h
            with torch.amp.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                h_in = lm.turbo_adapter.inject(h, e)
                h_core = lm._run_layers(h_in, lm.core_start, lm.core_end, causal_mask, position_ids, position_embeddings)
                h = lm.turbo_adapter.blend(h_prev, h_core, target_rms)
            pairs.append((h[bi, q_pos].float().cpu(), h_prev[bi, q_pos].float().cpu()))
        return pairs

    @torch.no_grad()
    def infer_single(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_loops: int = 8,
        router_thresh: float = 0.5,
        halting_mode: str = "latent_gate",  # "latent_gate" (Coda once!) or "coda_conf" (v1 baseline)
        halt_thresh: float = 0.5,
        conf_thresh: float = 0.90,
        patience: int = 1,
        min_turbo_loops: int = 2,
    ) -> dict:
        """Single-query Auto-Turbo inference (batch_size == 1) with dynamic early exit."""
        assert input_ids.size(0) == 1, "infer_single expects batch_size == 1"
        lm = self.turbo_lm
        q_pos = (
            (attention_mask.sum(dim=1) - 1)
            if attention_mask is not None
            else torch.tensor([input_ids.size(1) - 1], device=input_ids.device)
        )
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

        # Route 2: Auto-ON -> dynamic Turbo loops
        use_bf16 = input_ids.device.type == "cuda"
        loops_used = max_loops

        if halting_mode == "latent_gate":
            # FAST PATH: Check lightweight h_t-only halting gate inside loop; run Coda ONLY ONCE!
            for t in range(1, max_loops):
                h_prev = h
                with torch.amp.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    h_in = lm.turbo_adapter.inject(h, e)
                    h_core = lm._run_layers(h_in, lm.core_start, lm.core_end, causal_mask, position_ids, position_embeddings)
                    h = lm.turbo_adapter.blend(h_prev, h_core, target_rms)

                if (t + 1) >= min_turbo_loops:
                    p_halt = float(torch.sigmoid(self.halting_gate(h[:, q_idx]))[0].item())
                    if p_halt >= halt_thresh:
                        loops_used = t + 1
                        break

            with torch.amp.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                with lm._adapter_off():
                    h_coda = lm._run_layers(h, lm.core_end, lm.n_layers, causal_mask, position_ids, position_embeddings)
                    final_logits = lm._readout(h_coda)
        else:
            # v1 baseline: run Coda on every loop step to check softmax stability
            prev_pred = -1
            streak = 0
            final_logits = None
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
