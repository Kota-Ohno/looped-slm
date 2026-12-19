"""Zero-Forgetting Thinking Turbo Button for Pretrained Causal LLMs (Llama / Qwen2).

Key Architectural Guarantee:
- When `num_loops == 1` (Turbo OFF):
    All LoRA adapters and loop modules are completely bypassed (`disable_adapter()`),
    and the unmodified pretrained model runs verbatim -> **0.000000% knowledge destruction**
    (bitwise identical logits and exact 0.0000 Perplexity delta on general text!).
- When `num_loops >= 2` (Turbo ON):
    Pass 0 (`t == 0`) runs the frozen pretrained Prelude + Core to produce the
    unmodified manifold state `h_0` and its natural RMS scale `target_rms`.
    Passes `t = 1 .. T-1` activate Core LoRA adapters + Residual Input Injection +
    **Manifold-Scale-Preserving Residual Loop Blending**:
        h_in   = h + tanh(alpha) * proj([RMSNorm(h), RMSNorm(e)])
        h_core = Core_LoRA(h_in)
        h_raw  = h + tanh(beta) * (h_core - h)
        h_next = h_raw * (target_rms / rms(h_raw))   # preserves pretrained scale, prevents norm drift!
"""

from __future__ import annotations

from contextlib import nullcontext
import copy
from typing import Optional

import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache


class TurboLoopAdapter(nn.Module):
    """Residual Input Injection + Manifold-Scale-Preserving Loop Blending."""

    def __init__(self, hidden_size: int, init_beta: float = 0.15, preserve_manifold_norm: bool = True):
        super().__init__()
        self.preserve_manifold_norm = preserve_manifold_norm
        self.norm_h = nn.RMSNorm(hidden_size)
        self.norm_e = nn.RMSNorm(hidden_size)
        self.proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.alpha = nn.Parameter(torch.zeros(hidden_size))
        self.beta = nn.Parameter(torch.full((hidden_size,), init_beta))
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)

    def inject(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        delta = self.proj(torch.cat([self.norm_h(h), self.norm_e(e)], dim=-1))
        return h + torch.tanh(self.alpha) * delta

    def blend(self, h_prev: torch.Tensor, h_core: torch.Tensor, target_rms: torch.Tensor) -> torch.Tensor:
        h_raw = h_prev + torch.tanh(self.beta) * (h_core - h_prev)
        if not self.preserve_manifold_norm:
            return h_raw
        cur_rms = h_raw.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        scale = (target_rms / cur_rms).to(h_raw.dtype)
        return h_raw * scale


class ZeroForgettingTurboLM(nn.Module):
    """Wraps a PEFT-adapted Llama or Qwen2 CausalLM with a Zero-Forgetting Turbo Button."""

    def __init__(
        self,
        peft_model: nn.Module,
        core_start: int,
        core_end: int,
        preserve_manifold_norm: bool = True,
        init_beta: float = 0.15,
    ):
        super().__init__()
        self.peft_model = peft_model
        self.has_peft = hasattr(peft_model, "disable_adapter")
        inner = peft_model.base_model.model if self.has_peft else peft_model
        self.backbone = inner.model
        self.lm_head = inner.lm_head
        self.core_start = core_start
        self.core_end = core_end
        self.n_layers = len(self.backbone.layers)
        assert 0 <= core_start < core_end <= self.n_layers

        hidden_size = inner.config.hidden_size
        self.turbo_adapter = TurboLoopAdapter(
            hidden_size, init_beta=init_beta, preserve_manifold_norm=preserve_manifold_norm
        )
        # Optional zero-overhead inference cache (populated by enable_fast_inference())
        self._fast_base_core: Optional[nn.ModuleList] = None
        self._fast_turbo_core: Optional[nn.ModuleList] = None
        self._fast_turbo_adapter: Optional[TurboLoopAdapter] = None

    @staticmethod
    def _strip_peft_linears(module: nn.Module, merge: bool) -> nn.Module:
        """Replace PEFT LoRA wrappers with plain nn.Linear (either unmodified or merged)."""
        for child_name, child in list(module.named_children()):
            if hasattr(child, "base_layer") and hasattr(child, "lora_A"):
                base_lin = child.base_layer
                if merge:
                    new_lin = copy.deepcopy(base_lin)
                    adapter_names = getattr(child, "active_adapters", ["default"])
                    adapter_name = adapter_names[0] if isinstance(adapter_names, list) else adapter_names
                    if adapter_name in child.lora_A and adapter_name in child.lora_B:
                        scaling = float(child.scaling[adapter_name])
                        A = child.lora_A[adapter_name].weight
                        B = child.lora_B[adapter_name].weight
                        with torch.no_grad():
                            delta = (B.float() @ A.float()) * scaling
                            new_lin.weight.copy_((base_lin.weight.float() + delta).to(base_lin.weight.dtype))
                    setattr(module, child_name, new_lin)
                else:
                    setattr(module, child_name, copy.deepcopy(base_lin))
            else:
                ZeroForgettingTurboLM._strip_peft_linears(child, merge=merge)
        return module

    def enable_fast_inference(self) -> None:
        """Eliminate PEFT wrapper & disable_adapter() Python dispatch during inference.

        Builds two plain-PyTorch copies of ONLY the Core layers (`core_start..core_end`):
        - `_fast_base_core`: unmodified base weights (bitwise identical to base LLM!)
        - `_fast_turbo_core`: LoRA weights merged into plain `nn.Linear`s (zero wrapper overhead!)
        Leaves the underlying PEFT model untouched.
        """
        if not self.has_peft:
            return
        device = next(self.backbone.parameters()).device
        dtype = next(self.backbone.parameters()).dtype
        core_slices = [self.backbone.layers[i] for i in range(self.core_start, self.core_end)]
        self._fast_base_core = nn.ModuleList(
            [self._strip_peft_linears(copy.deepcopy(lyr), merge=False) for lyr in core_slices]
        ).to(device=device).eval()
        self._fast_turbo_core = nn.ModuleList(
            [self._strip_peft_linears(copy.deepcopy(lyr), merge=True) for lyr in core_slices]
        ).to(device=device).eval()
        self._fast_turbo_adapter = copy.deepcopy(self.turbo_adapter).to(device=device, dtype=dtype).eval()

    def disable_fast_inference(self) -> None:
        self._fast_base_core = None
        self._fast_turbo_core = None
        self._fast_turbo_adapter = None

    def _run_layer_list(
        self,
        hidden_states: torch.Tensor,
        layers: nn.ModuleList,
        causal_mask: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: Optional[DynamicCache] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        for lyr in layers:
            if past_key_values is not None:
                layer_out = lyr(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    position_embeddings=position_embeddings,
                )
            else:
                layer_out = lyr(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out
        return hidden_states

    def _run_layers(
        self,
        hidden_states: torch.Tensor,
        start: int,
        end: int,
        causal_mask: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: Optional[DynamicCache] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        for idx in range(start, end):
            if past_key_values is not None:
                layer_out = self.backbone.layers[idx](
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    position_embeddings=position_embeddings,
                )
            else:
                layer_out = self.backbone.layers[idx](
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out
        return hidden_states

    def _build_4d_causal_mask(
        self, attention_mask: Optional[torch.Tensor], seq_len: int, bsz: int, dtype: torch.dtype, device: torch.device
    ) -> Optional[torch.Tensor]:
        if attention_mask is None:
            return None
        # If no padding tokens exist anywhere in batch, return None so SDPA uses native fast causal path
        if bool((attention_mask == 1).all().item()):
            return None
        min_val = torch.finfo(dtype).min
        tri = torch.triu(torch.full((seq_len, seq_len), min_val, dtype=dtype, device=device), diagonal=1)
        causal_mask = tri.unsqueeze(0).unsqueeze(0).expand(bsz, 1, seq_len, seq_len).clone()
        pad_mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
        return causal_mask.masked_fill(pad_mask, min_val)

    def _readout(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.backbone.norm(h))

    def _adapter_off(self):
        return self.peft_model.disable_adapter() if self.has_peft else nullcontext()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        num_loops: int = 1,
        return_all_steps: bool = False,
        return_diagnostics: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | list[float]]:
        assert num_loops >= 1
        # Turbo OFF (num_loops == 1): delegate directly to unmodified base model!
        if num_loops == 1 and not return_all_steps and not return_diagnostics:
            with self._adapter_off():
                out = self.peft_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            return {"logits": out.logits}

        bsz, seq_len = input_ids.shape
        device = input_ids.device

        # Pass 0 (t == 0): ALWAYS run with adapters disabled -> exact base manifold & scale!
        with self._adapter_off():
            inputs_embeds = self.backbone.embed_tokens(input_ids)
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
            position_embeddings = self.backbone.rotary_emb(inputs_embeds, position_ids)
            causal_mask = self._build_4d_causal_mask(attention_mask, seq_len, bsz, inputs_embeds.dtype, device)

            e = self._run_layers(inputs_embeds, 0, self.core_start, causal_mask, position_ids, position_embeddings)
            h = self._run_layers(e, self.core_start, self.core_end, causal_mask, position_ids, position_embeddings)

            # Anchor the natural pretrained RMS norm of each token position at layer core_end
            target_rms = h.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6).detach()

            all_logits: list[torch.Tensor] = []
            step_deltas: list[float] = []
            if return_all_steps or num_loops == 1:
                h_coda0 = self._run_layers(h, self.core_end, self.n_layers, causal_mask, position_ids, position_embeddings)
                logits0 = self._readout(h_coda0)
                if return_all_steps:
                    all_logits.append(logits0)
                if num_loops == 1:
                    res: dict = {"logits": logits0}
                    if return_all_steps:
                        res["all_logits"] = all_logits
                    if return_diagnostics:
                        res["step_deltas"] = [0.0]
                    return res

        # Passes t = 1 .. num_loops - 1 (Turbo ON): Core LoRA + Input Injection + Manifold-Scale Blending!
        for _ in range(1, num_loops):
            h_prev = h
            h_in = self.turbo_adapter.inject(h, e)
            h_core = self._run_layers(h_in, self.core_start, self.core_end, causal_mask, position_ids, position_embeddings)
            h = self.turbo_adapter.blend(h_prev, h_core, target_rms)

            if return_diagnostics:
                with torch.no_grad():
                    diff = (h - h_prev).float().norm(dim=-1)
                    denom = h_prev.float().norm(dim=-1).clamp_min(1e-6)
                    step_deltas.append(float((diff / denom).mean().item()))

            if return_all_steps:
                with self._adapter_off():
                    h_coda = self._run_layers(h, self.core_end, self.n_layers, causal_mask, position_ids, position_embeddings)
                    all_logits.append(self._readout(h_coda))

        if return_all_steps:
            logits = all_logits[-1]
        else:
            with self._adapter_off():
                h_coda = self._run_layers(h, self.core_end, self.n_layers, causal_mask, position_ids, position_embeddings)
                logits = self._readout(h_coda)

        out_dict: dict = {"logits": logits}
        if return_all_steps:
            out_dict["all_logits"] = all_logits
        if return_diagnostics:
            out_dict["step_deltas"] = step_deltas
        return out_dict

    def _step_cached(
        self,
        step_ids: torch.Tensor,
        position_ids: torch.Tensor,
        num_loops: int,
        base_cache: DynamicCache,
        loop_caches: Optional[list[DynamicCache]],
        use_bf16: bool,
    ) -> torch.Tensor:
        """Run a single prefill `(1, L)` or decode `(1, 1)` step using exact per-loop DynamicCaches."""
        fast = self._fast_base_core is not None and self._fast_turbo_core is not None
        with torch.amp.autocast(device_type=step_ids.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if fast:
                inputs_embeds = self.backbone.embed_tokens(step_ids)
                position_embeddings = self.backbone.rotary_emb(inputs_embeds, position_ids)
                e = self._run_layers(
                    inputs_embeds, 0, self.core_start, None, position_ids, position_embeddings,
                    past_key_values=base_cache, use_cache=True,
                )
                h = self._run_layer_list(
                    e, self._fast_base_core, None, position_ids, position_embeddings,
                    past_key_values=base_cache, use_cache=True,
                )
                target_rms = h.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                adapter = self._fast_turbo_adapter if self._fast_turbo_adapter is not None else self.turbo_adapter
                for t in range(1, num_loops):
                    h_prev = h
                    h_in = adapter.inject(h, e)
                    lc = loop_caches[t - 1] if loop_caches is not None else None
                    h_core = self._run_layer_list(
                        h_in, self._fast_turbo_core, None, position_ids, position_embeddings,
                        past_key_values=lc, use_cache=True,
                    )
                    h = adapter.blend(h_prev, h_core, target_rms)
                h_coda = self._run_layers(
                    h, self.core_end, self.n_layers, None, position_ids, position_embeddings,
                    past_key_values=base_cache, use_cache=True,
                )
                return self._readout(h_coda[:, -1:, :])[:, -1, :]

            # Fallback PEFT path (when enable_fast_inference() has not been called)
            with self._adapter_off():
                inputs_embeds = self.backbone.embed_tokens(step_ids)
                position_embeddings = self.backbone.rotary_emb(inputs_embeds, position_ids)
                e = self._run_layers(
                    inputs_embeds, 0, self.core_start, None, position_ids, position_embeddings,
                    past_key_values=base_cache, use_cache=True,
                )
                h = self._run_layers(
                    e, self.core_start, self.core_end, None, position_ids, position_embeddings,
                    past_key_values=base_cache, use_cache=True,
                )
                target_rms = h.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

            for t in range(1, num_loops):
                h_prev = h
                h_in = self.turbo_adapter.inject(h, e)
                lc = loop_caches[t - 1] if loop_caches is not None else None
                h_core = self._run_layers(
                    h_in, self.core_start, self.core_end, None, position_ids, position_embeddings,
                    past_key_values=lc, use_cache=True,
                )
                h = self.turbo_adapter.blend(h_prev, h_core, target_rms)

            with self._adapter_off():
                h_coda = self._run_layers(
                    h, self.core_end, self.n_layers, None, position_ids, position_embeddings,
                    past_key_values=base_cache, use_cache=True,
                )
                logits = self._readout(h_coda[:, -1:, :])[:, -1, :]
        return logits

    @torch.no_grad()
    def generate_warp(
        self,
        input_ids: torch.Tensor,
        eos_token_id: int,
        num_loops: int = 3,
        max_new_tokens: int = 12,
        use_cache: bool = True,
    ) -> tuple[list[int], int]:
        """Greedy autoregressive decoding with recurrent depth and optional exact per-loop KV-cache.

        Expects `input_ids` of shape `(1, L)`. Stops immediately once `eos_token_id` is generated
        or `max_new_tokens` tokens have been produced.
        """
        assert input_ids.dim() == 2 and input_ids.size(0) == 1, f"Expected shape (1, L), got {tuple(input_ids.shape)}"
        assert num_loops >= 1
        assert max_new_tokens >= 1

        device = input_ids.device
        use_bf16 = device.type == "cuda"
        generated: list[int] = []

        if not use_cache:
            cur_ids = input_ids
            for _ in range(max_new_tokens):
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = self.forward(cur_ids, attention_mask=None, num_loops=num_loops)["logits"]
                next_tok = logits[:, -1, :].argmax(dim=-1)
                next_id = int(next_tok.item())
                generated.append(next_id)
                if next_id == eos_token_id:
                    break
                cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(0)], dim=1)
            return generated, len(generated)

        # Exact KV-cached path: base_cache covers non-overlapping Prelude/Core0/Coda;
        # loop_caches[t-1] covers Core pass t (t=1..num_loops-1).
        seq_len = input_ids.size(1)
        base_cache = DynamicCache()
        loop_caches = [DynamicCache() for _ in range(num_loops - 1)] if num_loops >= 2 else None

        # Step 0: prefill
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        step_logits = self._step_cached(input_ids, pos_ids, num_loops, base_cache, loop_caches, use_bf16)
        next_tok = step_logits.argmax(dim=-1)
        next_id = int(next_tok.item())
        generated.append(next_id)

        cur_pos = seq_len
        if next_id != eos_token_id:
            for _ in range(1, max_new_tokens):
                pos_1 = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
                step_logits = self._step_cached(next_tok.unsqueeze(0), pos_1, num_loops, base_cache, loop_caches, use_bf16)
                next_tok = step_logits.argmax(dim=-1)
                next_id = int(next_tok.item())
                generated.append(next_id)
                cur_pos += 1
                if next_id == eos_token_id:
                    break

        return generated, len(generated)
