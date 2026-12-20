"""Live AST Calculator Decoding for standard CausalLMs and ZeroForgettingTurboLM.

Whenever the model emits `=` inside an equation segment (before `####`), the pending
arithmetic expression after the last `;` or `\\n` is safely evaluated with an AST-based
evaluator (`safe_eval_arithmetic`). The exact numeric result tokens are injected straight
into the KV-cache in a single multi-token forward call `[eq_token] + val_ids` — zero
KV-cache rollback and zero external network/exec calls.
"""

from __future__ import annotations

from typing import Optional

import torch
from transformers.cache_utils import DynamicCache

from .tasks.gsm8k_utils import safe_eval_arithmetic
from .turbo import ZeroForgettingTurboLM


def format_calc_result(val: float) -> str:
    """Format an evaluated float cleanly (`-0.0 -> '0'`, integer -> no decimal)."""
    if abs(val) < 1e-9:
        return "0"
    if abs(val - round(val)) < 1e-6:
        rounded = int(round(val))
        return "0" if rounded == 0 else str(rounded)
    s = f"{val:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def extract_pending_lhs(text: str) -> Optional[str]:
    """Extract the arithmetic expression immediately before a trailing `=` (if before `####`)."""
    if "####" in text or not text.endswith("="):
        return None
    body = text[:-1]
    cut = max(body.rfind(";"), body.rfind("\n"))
    lhs = body[cut + 1 :].strip() if cut >= 0 else body.strip()
    if not lhs or not any(op in lhs for op in "+-*/"):
        return None
    return lhs


@torch.no_grad()
def generate_standard_with_calc(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    eos_token_id: int,
    max_new_tokens: int = 128,
) -> dict:
    """Greedy bsz=1 decoding with live AST calculator injection & exact DynamicCache."""
    assert input_ids.dim() == 2 and input_ids.size(0) == 1, f"Expected (1, L), got {tuple(input_ids.shape)}"
    device = input_ids.device
    use_bf16 = device.type == "cuda"

    generated_ids: list[int] = []
    calc_calls = 0
    seq_len = input_ids.size(1)

    pkv = DynamicCache()
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        out = model(input_ids=input_ids, past_key_values=pkv, use_cache=True)
    next_id = int(out.logits[:, -1, :].argmax(dim=-1).item())
    generated_ids.append(next_id)
    cur_pos = seq_len

    while len(generated_ids) < max_new_tokens and next_id != eos_token_id:
        tok_text = tokenizer.decode([next_id], skip_special_tokens=True)
        if tok_text.endswith("="):
            cur_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            lhs = extract_pending_lhs(cur_text)
            val = safe_eval_arithmetic(lhs) if lhs is not None else None
            if val is not None:
                val_str = format_calc_result(val)
                val_ids = tokenizer.encode(val_str, add_special_tokens=False)
                remaining = max_new_tokens - len(generated_ids)
                if remaining > 0 and val_ids:
                    if len(val_ids) > remaining:
                        val_ids = val_ids[:remaining]
                    for tid in [next_id] + val_ids:
                        step_ids = torch.tensor([[tid]], dtype=torch.long, device=device)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            out = model(input_ids=step_ids, past_key_values=pkv, use_cache=True)
                        cur_pos += 1
                    generated_ids.extend(val_ids)
                    calc_calls += 1
                    next_id = int(out.logits[:, -1, :].argmax(dim=-1).item())
                    if len(generated_ids) < max_new_tokens:
                        generated_ids.append(next_id)
                    continue

        step_ids = torch.tensor([[next_id]], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(input_ids=step_ids, past_key_values=pkv, use_cache=True)
        cur_pos += 1
        next_id = int(out.logits[:, -1, :].argmax(dim=-1).item())
        generated_ids.append(next_id)

    return {"generated_ids": generated_ids, "n_tokens": len(generated_ids), "calc_calls": calc_calls}


@torch.no_grad()
def generate_turbo_with_calc(
    turbo: ZeroForgettingTurboLM,
    tokenizer,
    input_ids: torch.Tensor,
    eos_token_id: int,
    num_loops: int,
    max_new_tokens: int = 128,
) -> dict:
    """Greedy bsz=1 ZeroForgettingTurboLM decoding with live AST calculator & exact per-loop KV-cache."""
    assert input_ids.dim() == 2 and input_ids.size(0) == 1, f"Expected (1, L), got {tuple(input_ids.shape)}"
    assert num_loops >= 1
    device = input_ids.device
    use_bf16 = device.type == "cuda"

    generated_ids: list[int] = []
    calc_calls = 0
    seq_len = input_ids.size(1)

    base_cache = DynamicCache()
    loop_caches = [DynamicCache() for _ in range(num_loops - 1)] if num_loops >= 2 else None

    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    step_logits = turbo._step_cached(input_ids, pos_ids, num_loops, base_cache, loop_caches, use_bf16)
    next_id = int(step_logits.argmax(dim=-1).item())
    generated_ids.append(next_id)
    cur_pos = seq_len

    while len(generated_ids) < max_new_tokens and next_id != eos_token_id:
        tok_text = tokenizer.decode([next_id], skip_special_tokens=True)
        if tok_text.endswith("="):
            cur_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            lhs = extract_pending_lhs(cur_text)
            val = safe_eval_arithmetic(lhs) if lhs is not None else None
            if val is not None:
                val_str = format_calc_result(val)
                val_ids = tokenizer.encode(val_str, add_special_tokens=False)
                remaining = max_new_tokens - len(generated_ids)
                if remaining > 0 and val_ids:
                    if len(val_ids) > remaining:
                        val_ids = val_ids[:remaining]
                    # Feed tokens 1-by-1 to avoid SDPA top-left causal masking on (1 < q_len < kv_len)
                    for tid in [next_id] + val_ids:
                        t_ids = torch.tensor([[tid]], dtype=torch.long, device=device)
                        t_pos = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
                        step_logits = turbo._step_cached(t_ids, t_pos, num_loops, base_cache, loop_caches, use_bf16)
                        cur_pos += 1
                    generated_ids.extend(val_ids)
                    calc_calls += 1
                    next_id = int(step_logits.argmax(dim=-1).item())
                    if len(generated_ids) < max_new_tokens:
                        generated_ids.append(next_id)
                    continue

        step_ids = torch.tensor([[next_id]], dtype=torch.long, device=device)
        pos_1 = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        step_logits = turbo._step_cached(step_ids, pos_1, num_loops, base_cache, loop_caches, use_bf16)
        cur_pos += 1
        next_id = int(step_logits.argmax(dim=-1).item())
        generated_ids.append(next_id)

    return {"generated_ids": generated_ids, "n_tokens": len(generated_ids), "calc_calls": calc_calls}
