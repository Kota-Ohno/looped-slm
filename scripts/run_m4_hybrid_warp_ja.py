"""Milestone 4: Zero-Forgetting Latent-Warp CoT (Stride-K Hybrid) on Japanese Qwen2.5-0.5B-Instruct.

Compares 5 architectures under identical 0-leakage online streaming data and 3-stage curriculum
(ID D=1..4 -> OOD D=5..8 -> Extreme OOD D=9..12):
  1. full_cot_lora  : Explicit token-by-token CoT (D+1 nodes + arrows + Final)
  2. standard_warp2 : Stride K=2 Warp, T=1 (no recurrent loops)
  3. standard_warp3 : Stride K=3 Warp, T=1 (no recurrent loops)
  4. turbo_warp2    : Stride K=2 Latent Warp with ZeroForgettingTurboLM (num_loops=3: 1 frozen + 2 turbo)
  5. turbo_warp3    : Stride K=3 Latent Warp with ZeroForgettingTurboLM (num_loops=4: 1 frozen + 3 turbo)

Key Engineering Guarantees:
- Never concatenates entity names as strings and re-tokenizes; always appends exact single-token IDs.
- Post-training bitwise Zero-Forgetting check at T=1 (`max_logit_diff == 0.0`, `PPL delta == +0.0000`).
- Single teacher-forced forward pass per batch for Warp models (loss computed only at checkpoint positions).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from looped_slm.tasks.pointer_chasing import _sample_pointer_example, generate_pointer_split, verify_disjoint_pointer_splits
from looped_slm.trainer import set_seed
from looped_slm.turbo import ZeroForgettingTurboLM
from run_m2_turbo_vs_cot import (
    GENERAL_JA_TEXTS,
    compute_general_ppl,
    format_cot_pair,
    get_chain,
    parse_cot_answer,
    select_entity_names,
)


def build_warp_checkpoints(chain: list[int], stride: int) -> list[int]:
    """Return chain indices [0, stride, 2*stride, ..., len(chain)-1]."""
    assert stride >= 1 and len(chain) >= 2
    ckpt_pos = [0]
    last = len(chain) - 1
    while ckpt_pos[-1] < last:
        ckpt_pos.append(min(ckpt_pos[-1] + stride, last))
    return ckpt_pos


def build_warp_prompt_ids(ex, names: list[str], name_tok_ids: list[int], tokenizer) -> list[int]:
    """Build prompt token IDs by appending the exact single-token source entity ID."""
    rules = "。".join(f"{names[u]}は{names[v]}につながる" for u, v in ex.edges)
    prefix_ids = tokenizer.encode(f"規則：{rules}。経路：", add_special_tokens=True)
    return prefix_ids + [name_tok_ids[ex.src]]


def encode_warp_batch(
    examples,
    names: list[str],
    name_tok_ids: list[int],
    tokenizer,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a batch of Warp checkpoint sequences for a single teacher-forced pass.

    Returns:
        input_ids   : (B, L) padded on the right
        attn_mask   : (B, L)
        ckpt_mask   : (B, L) bool mask selecting checkpoint readout positions
        final_tgts  : (N_ckpt,) flattened next-checkpoint token targets (ending with eos_token_id)
        shape_tgts  : (N_ckpt, stride) latent trajectory targets for turbo passes t=1..stride
    """
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    seqs: list[list[int]] = []
    ckpt_positions: list[list[int]] = []
    flat_final: list[int] = []
    flat_shape: list[list[int]] = []

    for ex in examples:
        chain = get_chain(ex)
        ckpt_idx = build_warp_checkpoints(chain, stride)
        prompt_ids = build_warp_prompt_ids(ex, names, name_tok_ids, tokenizer)

        # Input sequence ends at the terminal sink node c_D (nothing predicts after EOS)
        target_node_ids = [name_tok_ids[chain[p]] for p in ckpt_idx[1:]]
        seq = prompt_ids + target_node_ids
        p_end = len(prompt_ids) - 1
        positions = [p_end + j for j in range(len(ckpt_idx))]

        seqs.append(seq)
        ckpt_positions.append(positions)

        for j, idx_pos in enumerate(ckpt_idx):
            if j < len(ckpt_idx) - 1:
                nxt_pos = ckpt_idx[j + 1]
                flat_final.append(name_tok_ids[chain[nxt_pos]])
                flat_shape.append([name_tok_ids[chain[min(idx_pos + t, nxt_pos)]] for t in range(1, stride + 1)])
            else:
                flat_final.append(eos_id)
                flat_shape.append([eos_id] * stride)

    bsz = len(seqs)
    max_len = max(len(s) for s in seqs)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    ckpt_mask = torch.zeros((bsz, max_len), dtype=torch.bool)

    for i, (s, pos_list) in enumerate(zip(seqs, ckpt_positions)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, : len(s)] = 1
        for p in pos_list:
            ckpt_mask[i, p] = True

    final_tgts = torch.tensor(flat_final, dtype=torch.long)
    shape_tgts = torch.tensor(flat_shape, dtype=torch.long)
    return input_ids, attn_mask, ckpt_mask, final_tgts, shape_tgts


def parse_warp_sink_token(gen_ids: list[int], eos_token_id: int) -> int:
    """Return the last generated token before the first EOS token (or -1 if empty)."""
    if eos_token_id in gen_ids:
        cut = gen_ids.index(eos_token_id)
        seq = gen_ids[:cut]
    else:
        seq = gen_ids
    return seq[-1] if seq else -1


def decode_warp_trace(gen_ids: list[int], id_to_name: dict[int, str], eos_token_id: int) -> list[str]:
    out = []
    for tid in gen_ids:
        if tid == eos_token_id:
            out.append("<EOS>")
            break
        out.append(id_to_name.get(tid, f"<{tid}>"))
    return out


def save_turbo_adapter_checkpoint(turbo: ZeroForgettingTurboLM, path: Path) -> None:
    """Save only trainable parameters (LoRA + TurboLoopAdapter) to keep checkpoints tiny."""
    trainable_state = {k: v.detach().cpu() for k, v in turbo.state_dict().items() if k in {n for n, p in turbo.named_parameters() if p.requires_grad}}
    torch.save(trainable_state, path)


@torch.no_grad()
def eval_warp_split(
    model,
    examples,
    names: list[str],
    name_tok_ids: list[int],
    tokenizer,
    device: torch.device,
    is_turbo: bool,
    num_loops: int,
    max_new_tokens: int,
    n_latency: int = 40,
    record_samples: int = 10,
) -> tuple[dict, dict, list[dict]]:
    """Evaluate a Warp model (standard via model.generate, turbo via generate_warp).

    Runs batch_size=1 to measure exact real-world single-query latency cleanly on the first
    `n_latency` examples after 3 warmups (with `torch.cuda.synchronize()`).
    """
    model.eval()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    id_to_name = {tid: nm for nm, tid in zip(names, name_tok_ids)}
    use_bf16 = device.type == "cuda"

    def _run_one(ex) -> tuple[list[int], int]:
        p_ids = build_warp_prompt_ids(ex, names, name_tok_ids, tokenizer)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        if is_turbo:
            return model.generate_warp(x, eos_token_id=eos_id, num_loops=num_loops, max_new_tokens=max_new_tokens)
        am = torch.ones_like(x)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model.generate(
                input_ids=x,
                attention_mask=am,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        gen = out[0, x.size(1) :].tolist()
        if eos_id in gen:
            gen = gen[: gen.index(eos_id) + 1]
        return gen, len(gen)

    # Warmup for accurate timing
    for ex in examples[:3]:
        _ = _run_one(ex)
    if device.type == "cuda":
        torch.cuda.synchronize()

    cor = 0
    d_cor: dict[int, int] = {}
    d_tot: dict[int, int] = {}
    gen_lens: list[int] = []
    lat_ms_total = 0.0
    lat_toks: list[int] = []
    samples: list[dict] = []

    lat_count = min(n_latency, len(examples))
    for i, ex in enumerate(examples):
        if i < lat_count:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen_ids, n_tok = _run_one(ex)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_ms_total += (time.perf_counter() - t0) * 1000.0
            lat_toks.append(n_tok)
        else:
            gen_ids, n_tok = _run_one(ex)

        pred_id = parse_warp_sink_token(gen_ids, eos_id)
        ok = int(pred_id == name_tok_ids[ex.sink])
        cor += ok
        d_tot[ex.depth] = d_tot.get(ex.depth, 0) + 1
        d_cor[ex.depth] = d_cor.get(ex.depth, 0) + ok
        gen_lens.append(n_tok)

        if len(samples) < record_samples:
            chain = get_chain(ex)
            samples.append(
                {
                    "depth": ex.depth,
                    "gold_chain": [names[n] for n in chain],
                    "pred_trace": decode_warp_trace(gen_ids, id_to_name, eos_id),
                    "correct": bool(ok),
                    "n_tokens": n_tok,
                }
            )

    acc_res = {
        "accuracy": round(cor / max(1, len(examples)), 4),
        "by_depth": {str(d): round(d_cor[d] / max(1, d_tot[d]), 4) for d in sorted(d_tot)},
        "mean_gen_tokens": round(sum(gen_lens) / max(1, len(gen_lens)), 2),
    }
    lat_res = {
        "ms_per_query": round(lat_ms_total / max(1, lat_count), 2),
        "mean_gen_tokens": round(sum(lat_toks) / max(1, len(lat_toks)), 2),
        "n_queries": lat_count,
    }
    return acc_res, lat_res, samples


@torch.no_grad()
def eval_cot_split(
    model,
    examples,
    names: list[str],
    tokenizer,
    device: torch.device,
    max_new_tokens: int = 64,
    n_latency: int = 40,
    record_samples: int = 5,
) -> tuple[dict, dict, list[dict]]:
    """Evaluate full_cot_lora on a split with batched accuracy + exact single-query latency."""
    model.eval()
    cor = 0
    d_cor: dict[int, int] = {}
    d_tot: dict[int, int] = {}
    gen_lens: list[int] = []
    samples: list[dict] = []

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    for i in range(0, len(examples), 32):
        chunk = examples[i : i + 32]
        prompts = [format_cot_pair(ex, names, "ja")[0] for ex in chunk]
        enc = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        in_len = enc["input_ids"].size(1)
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for j, ex in enumerate(chunk):
            gen_ids = out_ids[j, in_len:]
            eos_pos = (gen_ids == tokenizer.eos_token_id).nonzero(as_tuple=False)
            n_tok = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else int(gen_ids.numel())
            gen_lens.append(n_tok)
            gen_txt = tokenizer.decode(gen_ids[:n_tok], skip_special_tokens=True)
            pred_name = parse_cot_answer(gen_txt, "ja")
            ok = int(pred_name == names[ex.sink])
            cor += ok
            d_tot[ex.depth] = d_tot.get(ex.depth, 0) + 1
            d_cor[ex.depth] = d_cor.get(ex.depth, 0) + ok
            if len(samples) < record_samples:
                samples.append(
                    {
                        "depth": ex.depth,
                        "gold_sink": names[ex.sink],
                        "pred_text": gen_txt,
                        "correct": bool(ok),
                        "n_tokens": n_tok,
                    }
                )
    tokenizer.padding_side = orig_side

    # Single-query latency benchmark
    lat_count = min(n_latency, len(examples))
    sample = examples[:lat_count]
    for ex in sample[:3]:
        p_txt = format_cot_pair(ex, names, "ja")[0]
        enc = tokenizer(p_txt, return_tensors="pt").to(device)
        _ = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    lat_toks: list[int] = []
    for ex in sample:
        p_txt = format_cot_pair(ex, names, "ja")[0]
        enc = tokenizer(p_txt, return_tensors="pt").to(device)
        in_l = enc["input_ids"].size(1)
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        lat_toks.append(int(out_ids.size(1) - in_l))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    acc_res = {
        "accuracy": round(cor / max(1, len(examples)), 4),
        "by_depth": {str(d): round(d_cor[d] / max(1, d_tot[d]), 4) for d in sorted(d_tot)},
        "mean_gen_tokens": round(sum(gen_lens) / max(1, len(gen_lens)), 2),
    }
    lat_res = {
        "ms_per_query": round(elapsed_ms / max(1, lat_count), 2),
        "mean_gen_tokens": round(sum(lat_toks) / max(1, len(lat_toks)), 2),
        "n_queries": lat_count,
    }
    return acc_res, lat_res, samples


def curriculum_depths(step: int, max_steps: int) -> list[int]:
    if step <= max_steps // 4:
        return [1, 2]
    if step <= max_steps // 2:
        return [1, 2, 3]
    return [1, 2, 3, 4]


def sample_online_batch(rng: random.Random, batch_size: int, depths: list[int], eval_hashes: set[str]):
    exs = []
    while len(exs) < batch_size:
        ex = _sample_pointer_example(rng, depth=rng.choice(depths), num_nodes=16, num_distractor_chains=2)
        if ex is not None and ex.canonical_hash not in eval_hashes:
            exs.append(ex)
    return exs


def train_and_eval_cot(args, tokenizer, names, val_id, ood_5_8, ext_9_12, eval_hashes, lora_cfg, base_ppl, device):
    set_seed(args.seed)
    base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
    model = get_peft_model(base, lora_cfg).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== [1/5] Training full_cot_lora (trainable={trainable:,}) ===", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    rng = random.Random(args.seed * 100 + 7)
    t0 = time.perf_counter()

    for step in range(1, args.max_steps + 1):
        model.train()
        depths = curriculum_depths(step, args.max_steps)
        exs = sample_online_batch(rng, args.batch_size, depths, eval_hashes)
        full_seqs, label_seqs = [], []
        for ex in exs:
            p_txt, t_txt = format_cot_pair(ex, names, "ja")
            p_ids = tokenizer.encode(p_txt, add_special_tokens=True)
            t_ids = tokenizer.encode(t_txt, add_special_tokens=False) + [tokenizer.eos_token_id]
            full_seqs.append(p_ids + t_ids)
            label_seqs.append([-100] * len(p_ids) + t_ids)
        ml = max(len(s) for s in full_seqs)
        x = torch.full((len(exs), ml), tokenizer.pad_token_id, dtype=torch.long)
        am = torch.zeros((len(exs), ml), dtype=torch.long)
        lbl = torch.full((len(exs), ml), -100, dtype=torch.long)
        for i, (s, l) in enumerate(zip(full_seqs, label_seqs)):
            x[i, : len(s)] = torch.tensor(s)
            am[i, : len(s)] = 1
            lbl[i, : len(l)] = torch.tensor(l)
        x, am, lbl = x.to(device), am.to(device), lbl.to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(input_ids=x, attention_mask=am, labels=lbl, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.max_steps:
            print(f"[full_cot_lora] step {step:3d}/{args.max_steps} D={depths} loss={loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    train_s = round(time.perf_counter() - t0, 1)
    ppl = compute_general_ppl(lambda x, am: model(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_JA_TEXTS, device)
    res_id, lat_id, _ = eval_cot_split(model, val_id, names, tokenizer, device, max_new_tokens=64, n_latency=20, record_samples=3)
    res_ood, lat_ood, samp_ood = eval_cot_split(model, ood_5_8, names, tokenizer, device, max_new_tokens=64, n_latency=40, record_samples=10)
    res_ext, lat_ext, samp_ext = eval_cot_split(model, ext_9_12, names, tokenizer, device, max_new_tokens=64, n_latency=40, record_samples=5)

    print(
        f"--> full_cot_lora: PPL={ppl:.4f} ({ppl-base_ppl:+.4f}) | "
        f"ID={res_id['accuracy']:.4f} ({res_id['mean_gen_tokens']}t) | "
        f"OOD={res_ood['accuracy']:.4f} ({res_ood['mean_gen_tokens']}t, {lat_ood['ms_per_query']}ms) | "
        f"EXT={res_ext['accuracy']:.4f} ({res_ext['mean_gen_tokens']}t, {lat_ext['ms_per_query']}ms)",
        flush=True,
    )
    print(f"    OOD by depth: {res_ood['by_depth']} | EXT by depth: {res_ext['by_depth']}", flush=True)

    del model, base
    torch.cuda.empty_cache()

    return {
        "trainable_params": trainable,
        "general_ppl": ppl,
        "general_ppl_delta": round(ppl - base_ppl, 4),
        "eval_id": res_id,
        "eval_ood": res_ood,
        "eval_ext": res_ext,
        "latency": {"id": lat_id, "ood": lat_ood, "ext": lat_ext},
        "samples_ood": samp_ood,
        "samples_ext": samp_ext,
        "train_seconds": train_s,
    }


def train_and_eval_warp(
    label: str,
    step_tag: str,
    stride: int,
    is_turbo: bool,
    max_new_tokens: int,
    args,
    tokenizer,
    names,
    name_tok_ids,
    val_id,
    ood_5_8,
    ext_9_12,
    eval_hashes,
    lora_cfg,
    base_ppl,
    probe_enc,
    ref_probe_logits,
    out_dir: Path,
    device,
):
    num_loops = (stride + 1) if is_turbo else 1
    set_seed(args.seed)
    base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
    peft_m = get_peft_model(base, lora_cfg)
    if is_turbo:
        model = ZeroForgettingTurboLM(peft_m, core_start=args.core_start, core_end=args.core_end, preserve_manifold_norm=True).to(device)
    else:
        model = peft_m.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in trainable_params)
    print(f"\n=== [{step_tag}] Training {label} (stride={stride}, is_turbo={is_turbo}, num_loops={num_loops}, trainable={trainable:,}) ===", flush=True)

    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    rng = random.Random(args.seed * 100 + 7)
    t0 = time.perf_counter()

    for step in range(1, args.max_steps + 1):
        model.train()
        depths = curriculum_depths(step, args.max_steps)
        exs = sample_online_batch(rng, args.batch_size, depths, eval_hashes)
        x, am, ckpt_mask, final_tgts, shape_tgts = encode_warp_batch(exs, names, name_tok_ids, tokenizer, stride=stride)
        x, am, ckpt_mask = x.to(device), am.to(device), ckpt_mask.to(device)
        final_tgts, shape_tgts = final_tgts.to(device), shape_tgts.to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if is_turbo:
                out = model(x, attention_mask=am, num_loops=num_loops, return_all_steps=True)
                final_logits = out["logits"][ckpt_mask]
                floss = F.cross_entropy(final_logits, final_tgts)
                # Passes t=1..stride supervise chain[min(idx_pos + t, nxt_pos)] (or EOS at sink)
                sloss = sum(F.cross_entropy(out["all_logits"][t][ckpt_mask], shape_tgts[:, t - 1]) for t in range(1, num_loops)) / stride
                loss = 0.5 * floss + 0.5 * sloss
            else:
                logits = model(input_ids=x, attention_mask=am, use_cache=False).logits[ckpt_mask]
                loss = F.cross_entropy(logits, final_tgts)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.max_steps:
            msg = f"[{label}] step {step:3d}/{args.max_steps} D={depths} loss={loss.item():.4f}"
            if is_turbo:
                msg += f" (floss={floss.item():.4f} sloss={sloss.item():.4f})"
            print(f"{msg} ({time.perf_counter()-t0:.1f}s)", flush=True)

    train_s = round(time.perf_counter() - t0, 1)

    extra_zero_forget: dict = {}
    if is_turbo:
        model.eval()
        with torch.no_grad():
            post_t1_logits = model(probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], num_loops=1)["logits"]
            max_diff = float((ref_probe_logits - post_t1_logits).abs().max().item())
        ppl = compute_general_ppl(lambda x, am: model(x, attention_mask=am, num_loops=1)["logits"], tokenizer, GENERAL_JA_TEXTS, device)
        extra_zero_forget = {"post_train_t1_max_logit_diff": max_diff}
        ckpt_path = out_dir / f"{label}_adapters.pt"
        save_turbo_adapter_checkpoint(model, ckpt_path)
        print(f"    Saved adapter checkpoint to {ckpt_path}", flush=True)
    else:
        ppl = compute_general_ppl(lambda x, am: model(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_JA_TEXTS, device)

    res_id, lat_id, _ = eval_warp_split(model, val_id, names, name_tok_ids, tokenizer, device, is_turbo, num_loops, max_new_tokens, n_latency=20, record_samples=3)
    res_ood, lat_ood, samp_ood = eval_warp_split(model, ood_5_8, names, name_tok_ids, tokenizer, device, is_turbo, num_loops, max_new_tokens, n_latency=40, record_samples=10)
    res_ext, lat_ext, samp_ext = eval_warp_split(model, ext_9_12, names, name_tok_ids, tokenizer, device, is_turbo, num_loops, max_new_tokens, n_latency=40, record_samples=10)

    zf_str = f", max_logit_diff={extra_zero_forget['post_train_t1_max_logit_diff']:.6f}" if is_turbo else ""
    print(
        f"--> {label}: PPL={ppl:.4f} ({ppl-base_ppl:+.4f}{zf_str}) | "
        f"ID={res_id['accuracy']:.4f} ({res_id['mean_gen_tokens']}t) | "
        f"OOD={res_ood['accuracy']:.4f} ({res_ood['mean_gen_tokens']}t, {lat_ood['ms_per_query']}ms) | "
        f"EXT={res_ext['accuracy']:.4f} ({res_ext['mean_gen_tokens']}t, {lat_ext['ms_per_query']}ms)",
        flush=True,
    )
    print(f"    OOD by depth: {res_ood['by_depth']} | EXT by depth: {res_ext['by_depth']}", flush=True)

    del model, peft_m, base
    torch.cuda.empty_cache()

    res = {
        "stride": stride,
        "is_turbo": is_turbo,
        "num_loops": num_loops,
        "trainable_params": trainable,
        "general_ppl": ppl,
        "general_ppl_delta": round(ppl - base_ppl, 4),
        "eval_id": res_id,
        "eval_ood": res_ood,
        "eval_ext": res_ext,
        "latency": {"id": lat_id, "ood": lat_ood, "ext": lat_ext},
        "samples_ood": samp_ood,
        "samples_ext": samp_ext,
        "train_seconds": train_s,
    }
    res.update(extra_zero_forget)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Milestone 4: Zero-Forgetting Latent-Warp CoT (Stride-K Hybrid)")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--core-start", type=int, default=8)
    p.add_argument("--core-end", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--n-eval", type=int, default=120)
    p.add_argument("--out-dir", type=str, default="runs/m4_hybrid_warp_qwen05b_ja")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model_id} (JA) on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    names, name_tok_ids = select_entity_names(tokenizer, "ja", k=16)
    print(f"Selected 16 single-token JA names: {names}", flush=True)
    print(f"Token IDs: {name_tok_ids} | eos_token_id={tokenizer.eos_token_id}", flush=True)

    # Disjoint 0-leakage splits: ID (D=1..4), OOD (D=5..8), Extreme OOD (D=9..12)
    val_id = generate_pointer_split(args.n_eval, [1, 2, 3, 4], args.seed * 10 + 11, num_nodes=16)
    h1 = {e.canonical_hash for e in val_id}
    ood_5_8 = generate_pointer_split(args.n_eval, [5, 6, 7, 8], args.seed * 10 + 12, num_nodes=16, exclude_hashes=h1)
    h2 = h1 | {e.canonical_hash for e in ood_5_8}
    ext_9_12 = generate_pointer_split(args.n_eval, [9, 10, 11, 12], args.seed * 10 + 13, num_nodes=16, exclude_hashes=h2)
    split_counts = verify_disjoint_pointer_splits(val_id=val_id, ood_5_8=ood_5_8, ext_9_12=ext_9_12)
    eval_hashes = h2 | {e.canonical_hash for e in ext_9_12}
    print(f"Disjoint eval splits verified: {split_counts}", flush=True)

    # Baseline unmodified model PPL & reference logits
    base_ref = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16).to(device)
    base_ref.eval()
    base_ppl = compute_general_ppl(lambda x, am: base_ref(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_JA_TEXTS, device)
    probe_enc = tokenizer(GENERAL_JA_TEXTS[:2], padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        ref_probe_logits = base_ref(input_ids=probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], use_cache=False).logits.clone()
    print(f"Base General JA PPL: {base_ppl:.4f}", flush=True)
    del base_ref
    torch.cuda.empty_cache()

    out_dir = Path(args.out_dir) / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary: dict = {
        "args": vars(args),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "entity_names": names,
        "split_counts": split_counts,
        "base_general_ppl": base_ppl,
        "models": {},
    }

    lora_layers = list(range(args.core_start, args.core_end))
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=lora_layers,
        lora_dropout=0.0,
        bias="none",
    )

    def _save():
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1. full_cot_lora
    summary["models"]["full_cot_lora"] = train_and_eval_cot(
        args, tokenizer, names, val_id, ood_5_8, ext_9_12, eval_hashes, lora_cfg, base_ppl, device
    )
    _save()

    # 2..5 Warp models
    warp_specs = [
        ("standard_warp2", "2/5", 2, False, 16),
        ("standard_warp3", "3/5", 3, False, 12),
        ("turbo_warp2", "4/5", 2, True, 16),
        ("turbo_warp3", "5/5", 3, True, 12),
    ]
    for label, tag, stride, is_turbo, max_new in warp_specs:
        summary["models"][label] = train_and_eval_warp(
            label=label,
            step_tag=tag,
            stride=stride,
            is_turbo=is_turbo,
            max_new_tokens=max_new,
            args=args,
            tokenizer=tokenizer,
            names=names,
            name_tok_ids=name_tok_ids,
            val_id=val_id,
            ood_5_8=ood_5_8,
            ext_9_12=ext_9_12,
            eval_hashes=eval_hashes,
            lora_cfg=lora_cfg,
            base_ppl=base_ppl,
            probe_enc=probe_enc,
            ref_probe_logits=ref_probe_logits,
            out_dir=out_dir,
            device=device,
        )
        _save()

    print("\n================ MILESTONE 4 SUMMARY ================", flush=True)
    for name, m in summary["models"].items():
        zf = f"diff={m['post_train_t1_max_logit_diff']:.6f}" if "post_train_t1_max_logit_diff" in m else "no-bypass"
        print(
            f"{name:15s} | PPL={m['general_ppl']:.4f} ({m['general_ppl_delta']:+.4f}, {zf}) | "
            f"ID={m['eval_id']['accuracy']:.3f} | "
            f"OOD={m['eval_ood']['accuracy']:.3f} ({m['eval_ood']['mean_gen_tokens']:.1f}t, {m['latency']['ood']['ms_per_query']:.1f}ms) | "
            f"EXT={m['eval_ext']['accuracy']:.3f} ({m['eval_ext']['mean_gen_tokens']:.1f}t, {m['latency']['ext']['ms_per_query']:.1f}ms)",
            flush=True,
        )
    print(f"Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
