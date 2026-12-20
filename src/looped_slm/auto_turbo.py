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


class TurboModeRouter(nn.Module):
    """Tiny multi-class Pass-0 router predicting execution mode (e.g. OFF / K=1 / K=2)."""

    def __init__(self, hidden_size: int, bottleneck: int = 64, num_modes: int = 3):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, bottleneck)
        self.fc2 = nn.Linear(bottleneck, num_modes)

    def forward(self, h0_query: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.fc1(self.norm(h0_query.float())))
        return self.fc2(x)


class AutoTurboLM(nn.Module):
    """Zero-Forgetting Auto-Turbo wrapper around `ZeroForgettingTurboLM`."""

    def __init__(self, turbo_lm: ZeroForgettingTurboLM, router_bottleneck: int = 64, num_modes: int = 3):
        super().__init__()
        self.turbo_lm = turbo_lm
        hidden_size = turbo_lm.backbone.config.hidden_size
        self.entry_router = TurboEntryRouter(hidden_size, bottleneck=router_bottleneck)
        self.halting_gate = TurboHaltingGate(hidden_size, bottleneck=router_bottleneck)
        self.mode_router = TurboModeRouter(hidden_size, bottleneck=router_bottleneck, num_modes=num_modes)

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

    @torch.no_grad()
    def generate_auto_warp(
        self,
        input_ids: torch.Tensor,
        eos_token_id: int,
        num_loops: int = 3,
        max_new_tokens_on: int = 16,
        max_new_tokens_off: int = 1,
        router_thresh: float = 0.5,
        use_cache: bool = True,
    ) -> dict:
        """Self-routed Zero-Forgetting Auto-Warp generation with exact KV-cache reuse.

        Runs Pass 0 (unmodified frozen base Prelude + Core) once to compute `h_0`:
        - Auto-OFF (`p_turbo < router_thresh`): finishes frozen Coda (bitwise 0.000000
          identical to unmodified base LLM) and decodes up to `max_new_tokens_off` tokens.
        - Auto-ON (`p_turbo >= router_thresh`): reuses the already-computed Pass-0 states
          and `base_cache` with zero wasted prefill, activates `num_loops - 1` Turbo passes
          using per-loop `DynamicCache`s, and decodes up to `max_new_tokens_on` tokens.
        """
        from transformers.cache_utils import DynamicCache

        assert input_ids.dim() == 2 and input_ids.size(0) == 1, f"Expected shape (1, L), got {tuple(input_ids.shape)}"
        assert num_loops >= 1
        assert max_new_tokens_on >= 1 and max_new_tokens_off >= 1

        lm = self.turbo_lm
        device = input_ids.device
        use_bf16 = device.type == "cuda"
        seq_len = input_ids.size(1)

        base_cache = DynamicCache() if use_cache else None
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0)

        # Pass 0: unmodified frozen Prelude + Core (populates base_cache[0..core_end-1] if use_cache)
        fast = lm._fast_base_core is not None and lm._fast_turbo_core is not None
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if fast:
                inputs_embeds = lm.backbone.embed_tokens(input_ids)
                position_embeddings = lm.backbone.rotary_emb(inputs_embeds, position_ids)
                e = lm._run_layers(
                    inputs_embeds, 0, lm.core_start, None, position_ids, position_embeddings,
                    past_key_values=base_cache, use_cache=use_cache,
                )
                h0 = lm._run_layer_list(
                    e, lm._fast_base_core, None, position_ids, position_embeddings,
                    past_key_values=base_cache, use_cache=use_cache,
                )
                target_rms = h0.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            else:
                with lm._adapter_off():
                    inputs_embeds = lm.backbone.embed_tokens(input_ids)
                    position_embeddings = lm.backbone.rotary_emb(inputs_embeds, position_ids)
                    e = lm._run_layers(
                        inputs_embeds, 0, lm.core_start, None, position_ids, position_embeddings,
                        past_key_values=base_cache, use_cache=use_cache,
                    )
                    h0 = lm._run_layers(
                        e, lm.core_start, lm.core_end, None, position_ids, position_embeddings,
                        past_key_values=base_cache, use_cache=use_cache,
                    )
                    target_rms = h0.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

        h0_query = h0[:, -1, :]
        p_turbo = float(torch.sigmoid(self.entry_router(h0_query))[0].item())

        # Route 1: Auto-OFF -> exact T=1 unmodified base model
        if p_turbo < router_thresh or num_loops == 1:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                if fast:
                    h_coda = lm._run_layers(
                        h0, lm.core_end, lm.n_layers, None, position_ids, position_embeddings,
                        past_key_values=base_cache, use_cache=use_cache,
                    )
                    first_logits = lm._readout(h_coda[:, -1:, :])[:, -1, :]
                else:
                    with lm._adapter_off():
                        h_coda = lm._run_layers(
                            h0, lm.core_end, lm.n_layers, None, position_ids, position_embeddings,
                            past_key_values=base_cache, use_cache=use_cache,
                        )
                        first_logits = lm._readout(h_coda[:, -1:, :])[:, -1, :]

            next_tok = first_logits.argmax(dim=-1)
            next_id = int(next_tok.item())
            generated = [next_id]
            cur_pos = seq_len
            cur_ids = input_ids

            if next_id != eos_token_id:
                for _ in range(1, max_new_tokens_off):
                    if use_cache:
                        step_ids = next_tok.unsqueeze(0)
                        step_pos = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            if fast:
                                emb_s = lm.backbone.embed_tokens(step_ids)
                                pe_s = lm.backbone.rotary_emb(emb_s, step_pos)
                                e_s = lm._run_layers(emb_s, 0, lm.core_start, None, step_pos, pe_s, past_key_values=base_cache, use_cache=True)
                                h_m = lm._run_layer_list(e_s, lm._fast_base_core, None, step_pos, pe_s, past_key_values=base_cache, use_cache=True)
                                h_s = lm._run_layers(h_m, lm.core_end, lm.n_layers, None, step_pos, pe_s, past_key_values=base_cache, use_cache=True)
                                step_logits = lm._readout(h_s[:, -1:, :])[:, -1, :]
                            else:
                                with lm._adapter_off():
                                    emb_s = lm.backbone.embed_tokens(step_ids)
                                    pe_s = lm.backbone.rotary_emb(emb_s, step_pos)
                                    h_s = lm._run_layers(
                                        emb_s, 0, lm.n_layers, None, step_pos, pe_s,
                                        past_key_values=base_cache, use_cache=True,
                                    )
                                    step_logits = lm._readout(h_s[:, -1:, :])[:, -1, :]
                        cur_pos += 1
                    else:
                        cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(0)], dim=1)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            step_logits = lm.forward(cur_ids, attention_mask=None, num_loops=1)["logits"][:, -1, :]
                    next_tok = step_logits.argmax(dim=-1)
                    next_id = int(next_tok.item())
                    generated.append(next_id)
                    if next_id == eos_token_id:
                        break

            return {
                "generated_ids": generated,
                "n_tokens": len(generated),
                "first_logits": first_logits,
                "turbo_activated": False,
                "p_turbo": p_turbo,
                "loops_used": 1,
            }

        # Route 2: Auto-ON -> reuse Pass-0 states & base_cache, run Turbo loops + Coda!
        loop_caches = [DynamicCache() for _ in range(num_loops - 1)] if use_cache else None
        h = h0
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            adapter = lm._fast_turbo_adapter if (fast and lm._fast_turbo_adapter is not None) else lm.turbo_adapter
            for t in range(1, num_loops):
                h_prev = h
                h_in = adapter.inject(h, e)
                lc = loop_caches[t - 1] if loop_caches is not None else None
                if fast:
                    h_core = lm._run_layer_list(
                        h_in, lm._fast_turbo_core, None, position_ids, position_embeddings,
                        past_key_values=lc, use_cache=use_cache,
                    )
                else:
                    h_core = lm._run_layers(
                        h_in, lm.core_start, lm.core_end, None, position_ids, position_embeddings,
                        past_key_values=lc, use_cache=use_cache,
                    )
                h = adapter.blend(h_prev, h_core, target_rms)

            if fast:
                h_coda = lm._run_layers(
                    h, lm.core_end, lm.n_layers, None, position_ids, position_embeddings,
                    past_key_values=base_cache, use_cache=use_cache,
                )
                first_logits = lm._readout(h_coda[:, -1:, :])[:, -1, :]
            else:
                with lm._adapter_off():
                    h_coda = lm._run_layers(
                        h, lm.core_end, lm.n_layers, None, position_ids, position_embeddings,
                        past_key_values=base_cache, use_cache=use_cache,
                    )
                    first_logits = lm._readout(h_coda[:, -1:, :])[:, -1, :]

        next_tok = first_logits.argmax(dim=-1)
        next_id = int(next_tok.item())
        generated = [next_id]
        cur_pos = seq_len
        cur_ids = input_ids

        if next_id != eos_token_id:
            for _ in range(1, max_new_tokens_on):
                if use_cache:
                    step_logits = lm._step_cached(
                        next_tok.unsqueeze(0),
                        torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                        num_loops=num_loops,
                        base_cache=base_cache,
                        loop_caches=loop_caches,
                        use_bf16=use_bf16,
                    )
                    cur_pos += 1
                else:
                    cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(0)], dim=1)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        step_logits = lm.forward(cur_ids, attention_mask=None, num_loops=num_loops)["logits"][:, -1, :]
                next_tok = step_logits.argmax(dim=-1)
                next_id = int(next_tok.item())
                generated.append(next_id)
                if next_id == eos_token_id:
                    break

        return {
            "generated_ids": generated,
            "n_tokens": len(generated),
            "first_logits": first_logits,
            "turbo_activated": True,
            "p_turbo": p_turbo,
            "loops_used": num_loops,
        }

    @torch.no_grad()
    def generate_adaptive_mode_warp(
        self,
        input_ids: torch.Tensor,
        eos_token_id: int,
        mode_loops: tuple[int, ...] = (1, 2, 3),
        mode_max_tokens: tuple[int, ...] = (1, 32, 24),
        use_cache: bool = True,
    ) -> dict:
        """Self-routed multi-mode generation (e.g. Mode 0: OFF T=1 / Mode 1: K=1 T=2 / Mode 2: K=2 T=3).

        Runs Pass 0 (unmodified frozen base Prelude + Core) once and feeds `h_0` at the
        last prompt token to `self.mode_router`. Respects `lm.enable_fast_inference()`
        when active and reuses `base_cache` with zero wasted prefill.
        """
        from transformers.cache_utils import DynamicCache

        assert input_ids.dim() == 2 and input_ids.size(0) == 1, f"Expected shape (1, L), got {tuple(input_ids.shape)}"
        assert len(mode_loops) == len(mode_max_tokens)

        lm = self.turbo_lm
        device = input_ids.device
        use_bf16 = device.type == "cuda"
        seq_len = input_ids.size(1)

        base_cache = DynamicCache() if use_cache else None
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        fast = lm._fast_base_core is not None and lm._fast_turbo_core is not None

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if fast:
                inputs_embeds = lm.backbone.embed_tokens(input_ids)
                position_embeddings = lm.backbone.rotary_emb(inputs_embeds, position_ids)
                e = lm._run_layers(
                    inputs_embeds, 0, lm.core_start, None, position_ids, position_embeddings,
                    past_key_values=base_cache, use_cache=use_cache,
                )
                h0 = lm._run_layer_list(
                    e, lm._fast_base_core, None, position_ids, position_embeddings,
                    past_key_values=base_cache, use_cache=use_cache,
                )
                target_rms = h0.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            else:
                with lm._adapter_off():
                    inputs_embeds = lm.backbone.embed_tokens(input_ids)
                    position_embeddings = lm.backbone.rotary_emb(inputs_embeds, position_ids)
                    e = lm._run_layers(
                        inputs_embeds, 0, lm.core_start, None, position_ids, position_embeddings,
                        past_key_values=base_cache, use_cache=use_cache,
                    )
                    h0 = lm._run_layers(
                        e, lm.core_start, lm.core_end, None, position_ids, position_embeddings,
                        past_key_values=base_cache, use_cache=use_cache,
                    )
                    target_rms = h0.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

        h0_query = h0[:, -1, :]
        mode_probs = F.softmax(self.mode_router(h0_query), dim=-1)[0]
        mode_id = int(mode_probs.argmax().item())
        num_loops = int(mode_loops[mode_id])
        max_toks = int(mode_max_tokens[mode_id])
        probs_list = [round(float(x), 4) for x in mode_probs.tolist()]

        # Mode with T=1 -> exact unmodified base path
        if num_loops == 1:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                if fast:
                    h_coda = lm._run_layers(
                        h0, lm.core_end, lm.n_layers, None, position_ids, position_embeddings,
                        past_key_values=base_cache, use_cache=use_cache,
                    )
                    first_logits = lm._readout(h_coda[:, -1:, :])[:, -1, :]
                else:
                    with lm._adapter_off():
                        h_coda = lm._run_layers(
                            h0, lm.core_end, lm.n_layers, None, position_ids, position_embeddings,
                            past_key_values=base_cache, use_cache=use_cache,
                        )
                        first_logits = lm._readout(h_coda[:, -1:, :])[:, -1, :]

            next_tok = first_logits.argmax(dim=-1)
            next_id = int(next_tok.item())
            generated = [next_id]
            cur_pos = seq_len
            cur_ids = input_ids
            if next_id != eos_token_id:
                for _ in range(1, max_toks):
                    if use_cache:
                        step_ids = next_tok.unsqueeze(0)
                        step_pos = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            if fast:
                                emb_s = lm.backbone.embed_tokens(step_ids)
                                pe_s = lm.backbone.rotary_emb(emb_s, step_pos)
                                e_s = lm._run_layers(emb_s, 0, lm.core_start, None, step_pos, pe_s, past_key_values=base_cache, use_cache=True)
                                h_m = lm._run_layer_list(e_s, lm._fast_base_core, None, step_pos, pe_s, past_key_values=base_cache, use_cache=True)
                                h_s = lm._run_layers(h_m, lm.core_end, lm.n_layers, None, step_pos, pe_s, past_key_values=base_cache, use_cache=True)
                                step_logits = lm._readout(h_s[:, -1:, :])[:, -1, :]
                            else:
                                with lm._adapter_off():
                                    emb_s = lm.backbone.embed_tokens(step_ids)
                                    pe_s = lm.backbone.rotary_emb(emb_s, step_pos)
                                    h_s = lm._run_layers(emb_s, 0, lm.n_layers, None, step_pos, pe_s, past_key_values=base_cache, use_cache=True)
                                    step_logits = lm._readout(h_s[:, -1:, :])[:, -1, :]
                        cur_pos += 1
                    else:
                        cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(0)], dim=1)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            step_logits = lm.forward(cur_ids, attention_mask=None, num_loops=1)["logits"][:, -1, :]
                    next_tok = step_logits.argmax(dim=-1)
                    next_id = int(next_tok.item())
                    generated.append(next_id)
                    if next_id == eos_token_id:
                        break

            return {
                "generated_ids": generated,
                "n_tokens": len(generated),
                "first_logits": first_logits,
                "mode_id": mode_id,
                "mode_probs": probs_list,
                "loops_used": 1,
            }

        # Mode with T>=2 -> reuse Pass-0 states & base_cache with `num_loops - 1` Turbo passes
        loop_caches = [DynamicCache() for _ in range(num_loops - 1)] if use_cache else None
        h = h0
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            adapter = lm._fast_turbo_adapter if (fast and lm._fast_turbo_adapter is not None) else lm.turbo_adapter
            for t in range(1, num_loops):
                h_prev = h
                h_in = adapter.inject(h, e)
                lc = loop_caches[t - 1] if loop_caches is not None else None
                if fast:
                    h_core = lm._run_layer_list(
                        h_in, lm._fast_turbo_core, None, position_ids, position_embeddings,
                        past_key_values=lc, use_cache=use_cache,
                    )
                else:
                    h_core = lm._run_layers(
                        h_in, lm.core_start, lm.core_end, None, position_ids, position_embeddings,
                        past_key_values=lc, use_cache=use_cache,
                    )
                h = adapter.blend(h_prev, h_core, target_rms)

            if fast:
                h_coda = lm._run_layers(
                    h, lm.core_end, lm.n_layers, None, position_ids, position_embeddings,
                    past_key_values=base_cache, use_cache=use_cache,
                )
                first_logits = lm._readout(h_coda[:, -1:, :])[:, -1, :]
            else:
                with lm._adapter_off():
                    h_coda = lm._run_layers(
                        h, lm.core_end, lm.n_layers, None, position_ids, position_embeddings,
                        past_key_values=base_cache, use_cache=use_cache,
                    )
                    first_logits = lm._readout(h_coda[:, -1:, :])[:, -1, :]

        next_tok = first_logits.argmax(dim=-1)
        next_id = int(next_tok.item())
        generated = [next_id]
        cur_pos = seq_len
        cur_ids = input_ids
        if next_id != eos_token_id:
            for _ in range(1, max_toks):
                if use_cache:
                    step_logits = lm._step_cached(
                        next_tok.unsqueeze(0),
                        torch.tensor([[cur_pos]], dtype=torch.long, device=device),
                        num_loops=num_loops,
                        base_cache=base_cache,
                        loop_caches=loop_caches,
                        use_bf16=use_bf16,
                    )
                    cur_pos += 1
                else:
                    cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(0)], dim=1)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        step_logits = lm.forward(cur_ids, attention_mask=None, num_loops=num_loops)["logits"][:, -1, :]
                next_tok = step_logits.argmax(dim=-1)
                next_id = int(next_tok.item())
                generated.append(next_id)
                if next_id == eos_token_id:
                    break

        return {
            "generated_ids": generated,
            "n_tokens": len(generated),
            "first_logits": first_logits,
            "mode_id": mode_id,
            "mode_probs": probs_list,
            "loops_used": num_loops,
        }
