"""Milestone 7: Scaling Law (Qwen2.5-0.5B vs 1.5B), Extreme-Depth Cliff (D=1..20), & 3-Seed Rigor.

Part A — 3-Seed Statistical Rigor (seed=42, 123, 456) & D=1..20 Cliff Analysis on Qwen/Qwen2.5-0.5B-Instruct:
  - 24 verified single-token Japanese entity names (supports D up to 20 with num_nodes=24).
  - 5 strictly disjoint 0-leakage splits (80 examples each = 20 per depth):
      id_1_4 (D=1..4), ood_5_8 (D=5..8), ext1_9_12 (D=9..12), ext2_13_16 (D=13..16), ext3_17_20 (D=17..20)
  - 3 seeds of standard_warp2 and turbo_warp2 (K=2, T=3, Fast Merged-Core KV-cache) + 1 seed of full_cot_lora.
  - Reports mean ± std across seeds, geometric compounding curve p_hop^ceil(D/2), and error breakdown
    (early_eos / off_chain_hop / max_tokens_hit).

Part B — Scale-Up Verification on Qwen/Qwen2.5-1.5B-Instruct (28L, Core layers[9..19]):
  - Tests full_cot_lora, standard_warp2, turbo_warp2 (K=2, T=3), and turbo_warp3 (K=3, T=4) on seed 42
    across D=1..20 + General JA PPL + T=1 bitwise diff + Fast Merged-Core KV-cached latency.
  - Gracefully logs error and falls back to 0.5B turbo_warp3 (1600-step convergence ablation) if 1.5B
    cannot be downloaded due to network/rate-limit.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from looped_slm.tasks.pointer_chasing import (
    _sample_pointer_example,
    generate_pointer_split,
    verify_disjoint_pointer_splits,
)
from looped_slm.trainer import set_seed
from looped_slm.turbo import ZeroForgettingTurboLM
from run_m2_turbo_vs_cot import (
    GENERAL_JA_TEXTS,
    compute_general_ppl,
    format_cot_pair,
    get_chain,
    parse_cot_answer,
)
from run_m4_hybrid_warp_ja import (
    build_warp_prompt_ids,
    curriculum_depths,
    encode_warp_batch,
    parse_warp_sink_token,
)


def select_ja_entities(tokenizer, k: int = 24) -> tuple[list[str], list[int]]:
    pool = [
        "大阪", "京都", "春", "夏", "秋", "冬", "山", "川", "海", "森",
        "星", "月", "花", "鳥", "風", "雪", "雲", "雨", "光", "音",
        "色", "夢", "空", "火", "水", "木", "石", "金", "銀", "鉄",
        "土", "草",
    ]
    names, ids = [], []
    seen_ids = set()
    for nm in pool:
        toks = tokenizer.encode(nm, add_special_tokens=False)
        if len(toks) == 1 and toks[0] not in seen_ids:
            names.append(nm)
            ids.append(toks[0])
            seen_ids.add(toks[0])
        if len(names) == k:
            break
    assert len(names) == k, f"Only found {len(names)}/{k} unique single-token JA names"
    return names, ids


def sample_online_batch_24(rng: random.Random, batch_size: int, depths: list[int], eval_hashes: set[str], num_nodes: int = 24):
    exs = []
    while len(exs) < batch_size:
        ex = _sample_pointer_example(rng, depth=rng.choice(depths), num_nodes=num_nodes, num_distractor_chains=2)
        if ex is not None and ex.canonical_hash not in eval_hashes:
            exs.append(ex)
    return exs


def make_splits(seed_base: int, n_per_bucket: int = 80, num_nodes: int = 24):
    s1 = generate_pointer_split(n_per_bucket, [1, 2, 3, 4], seed_base + 1, num_nodes=num_nodes)
    h = {e.canonical_hash for e in s1}
    s2 = generate_pointer_split(n_per_bucket, [5, 6, 7, 8], seed_base + 2, num_nodes=num_nodes, exclude_hashes=h)
    h |= {e.canonical_hash for e in s2}
    s3 = generate_pointer_split(n_per_bucket, [9, 10, 11, 12], seed_base + 3, num_nodes=num_nodes, exclude_hashes=h)
    h |= {e.canonical_hash for e in s3}
    s4 = generate_pointer_split(n_per_bucket, [13, 14, 15, 16], seed_base + 4, num_nodes=num_nodes, exclude_hashes=h)
    h |= {e.canonical_hash for e in s4}
    s5 = generate_pointer_split(n_per_bucket, [17, 18, 19, 20], seed_base + 5, num_nodes=num_nodes, exclude_hashes=h)
    counts = verify_disjoint_pointer_splits(id_1_4=s1, ood_5_8=s2, ext1_9_12=s3, ext2_13_16=s4, ext3_17_20=s5)
    all_hashes = h | {e.canonical_hash for e in s5}
    buckets = {
        "id_1_4": s1,
        "ood_5_8": s2,
        "ext1_9_12": s3,
        "ext2_13_16": s4,
        "ext3_17_20": s5,
    }
    return buckets, counts, all_hashes


def classify_warp_error(gen_ids: list[int], ex, name_tok_ids: list[int], eos_id: int, max_new_tokens: int) -> str:
    chain = get_chain(ex)
    chain_toks = {name_tok_ids[n] for n in chain}
    if eos_id not in gen_ids:
        return "max_tokens_hit"
    seq = gen_ids[: gen_ids.index(eos_id)]
    if not seq:
        return "early_eos"
    if all(t in chain_toks for t in seq):
        return "early_eos"
    return "off_chain_hop"


@torch.no_grad()
def eval_warp_buckets(
    model,
    buckets: dict,
    names: list[str],
    name_tok_ids: list[int],
    tokenizer,
    device: torch.device,
    is_turbo: bool,
    num_loops: int,
    max_new_tokens: int = 24,
    n_latency: int = 25,
) -> dict:
    model.eval()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    use_bf16 = device.type == "cuda"
    out = {}

    for bname, exs in buckets.items():
        def _run(ex):
            x = torch.tensor([build_warp_prompt_ids(ex, names, name_tok_ids, tokenizer)], dtype=torch.long, device=device)
            if is_turbo:
                return model.generate_warp(x, eos_id, num_loops=num_loops, max_new_tokens=max_new_tokens, use_cache=True)
            am = torch.ones_like(x)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                o = model.generate(input_ids=x, attention_mask=am, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_id)
            gen = o[0, x.size(1) :].tolist()
            if eos_id in gen:
                gen = gen[: gen.index(eos_id) + 1]
            return gen, len(gen)

        for ex in exs[:2]:
            _ = _run(ex)
        if device.type == "cuda":
            torch.cuda.synchronize()

        cor = 0
        toks = []
        lat_tot = 0.0
        lat_n = min(n_latency, len(exs))
        err_counts = {"early_eos": 0, "off_chain_hop": 0, "max_tokens_hit": 0}
        d_c: dict[int, int] = {}; d_t: dict[int, int] = {}

        for i, ex in enumerate(exs):
            if i < lat_n:
                if device.type == "cuda": torch.cuda.synchronize()
                t0 = time.perf_counter()
                gen_ids, n_tok = _run(ex)
                if device.type == "cuda": torch.cuda.synchronize()
                lat_tot += (time.perf_counter() - t0) * 1000.0
            else:
                gen_ids, n_tok = _run(ex)

            ok = int(parse_warp_sink_token(gen_ids, eos_id) == name_tok_ids[ex.sink])
            cor += ok
            toks.append(n_tok)
            if not ok:
                ec = classify_warp_error(gen_ids, ex, name_tok_ids, eos_id, max_new_tokens)
                err_counts[ec] += 1
            d_t[ex.depth] = d_t.get(ex.depth, 0) + 1
            d_c[ex.depth] = d_c.get(ex.depth, 0) + ok

        out[bname] = {
            "accuracy": round(cor / len(exs), 4),
            "mean_tokens": round(sum(toks) / len(toks), 2),
            "lat_ms": round(lat_tot / max(1, lat_n), 2),
            "errors": err_counts,
            "by_depth": {str(d): round(d_c[d] / d_t[d], 4) for d in sorted(d_t)},
        }
    return out


@torch.no_grad()
def eval_cot_buckets(model, buckets: dict, names: list[str], tokenizer, device: torch.device, max_new_tokens: int = 96, n_latency: int = 25) -> dict:
    model.eval()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    out = {}
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    for bname, exs in buckets.items():
        cor = 0
        toks = []
        d_c: dict[int, int] = {}; d_t: dict[int, int] = {}
        for i in range(0, len(exs), 20):
            chunk = exs[i : i + 20]
            prompts = [format_cot_pair(ex, names, "ja")[0] for ex in chunk]
            enc = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
            in_l = enc["input_ids"].size(1)
            o = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_id)
            for j, ex in enumerate(chunk):
                gen_ids = o[j, in_l:]
                ep = (gen_ids == eos_id).nonzero(as_tuple=False)
                nt = int(ep[0].item()) + 1 if len(ep) > 0 else int(gen_ids.numel())
                toks.append(nt)
                txt = tokenizer.decode(gen_ids[:nt], skip_special_tokens=True)
                ok = int(parse_cot_answer(txt, "ja") == names[ex.sink])
                cor += ok
                d_t[ex.depth] = d_t.get(ex.depth, 0) + 1
                d_c[ex.depth] = d_c.get(ex.depth, 0) + ok

        lat_n = min(n_latency, len(exs))
        tokenizer.padding_side = orig_side
        for ex in exs[:2]:
            enc = tokenizer(format_cot_pair(ex, names, "ja")[0], return_tensors="pt").to(device)
            _ = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_id)
        if device.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        for ex in exs[:lat_n]:
            enc = tokenizer(format_cot_pair(ex, names, "ja")[0], return_tensors="pt").to(device)
            _ = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_id)
        if device.type == "cuda": torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, lat_n)
        tokenizer.padding_side = "left"

        out[bname] = {
            "accuracy": round(cor / len(exs), 4),
            "mean_tokens": round(sum(toks) / len(toks), 2),
            "lat_ms": round(lat_ms, 2),
            "by_depth": {str(d): round(d_c[d] / d_t[d], 4) for d in sorted(d_t)},
        }
    tokenizer.padding_side = orig_side
    return out


def run_warp_model(
    model_id: str,
    core_start: int,
    core_end: int,
    seed: int,
    stride: int,
    is_turbo: bool,
    max_steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    buckets: dict,
    names: list[str],
    name_tok_ids: list[int],
    tokenizer,
    eval_hashes: set[str],
    base_ppl: float,
    probe_enc,
    ref_probe_logits,
    device: torch.device,
    label: str,
) -> dict:
    num_loops = (stride + 1) if is_turbo else 1
    set_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(range(core_start, core_end)),
        lora_dropout=0.0, bias="none",
    )
    peft_m = get_peft_model(base, lora_cfg)
    model = (
        ZeroForgettingTurboLM(peft_m, core_start=core_start, core_end=core_end, preserve_manifold_norm=True).to(device)
        if is_turbo else peft_m.to(device)
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    rng = random.Random(seed * 100 + 7)
    t0 = time.perf_counter()
    micro_bs = max(1, batch_size // grad_accum)

    for step in range(1, max_steps + 1):
        model.train()
        depths = curriculum_depths(step, max_steps)
        opt.zero_grad(set_to_none=True)
        last_loss = 0.0
        for _ in range(grad_accum):
            exs = sample_online_batch_24(rng, micro_bs, depths, eval_hashes, num_nodes=24)
            x, am, cm, ft, st = encode_warp_batch(exs, names, name_tok_ids, tokenizer, stride=stride)
            x, am, cm, ft, st = x.to(device), am.to(device), cm.to(device), ft.to(device), st.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if is_turbo:
                    out = model(x, attention_mask=am, num_loops=num_loops, return_all_steps=True)
                    floss = F.cross_entropy(out["logits"][cm], ft)
                    sloss = sum(F.cross_entropy(out["all_logits"][t][cm], st[:, t - 1]) for t in range(1, num_loops)) / stride
                    loss = (0.5 * floss + 0.5 * sloss) / grad_accum
                else:
                    loss = F.cross_entropy(model(input_ids=x, attention_mask=am, use_cache=False).logits[cm], ft) / grad_accum
            loss.backward()
            last_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 200 == 0 or step == max_steps:
            print(f"  [{label} s={seed}] step {step:4d}/{max_steps} loss={last_loss:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    train_s = round(time.perf_counter() - t0, 1)
    model.eval()
    extra = {}
    if is_turbo:
        with torch.no_grad():
            post_t1 = model(probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], num_loops=1)["logits"]
            extra["post_train_t1_max_logit_diff"] = float((ref_probe_logits - post_t1).abs().max().item())
        ppl = compute_general_ppl(lambda x, am: model(x, attention_mask=am, num_loops=1)["logits"], tokenizer, GENERAL_JA_TEXTS, device)
        model.enable_fast_inference()
    else:
        ppl = compute_general_ppl(lambda x, am: model(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_JA_TEXTS, device)

    res_b = eval_warp_buckets(model, buckets, names, name_tok_ids, tokenizer, device, is_turbo, num_loops, max_new_tokens=24)
    accs_str = " | ".join(f"{k}:{v['accuracy']:.3f}({v['lat_ms']:.0f}ms)" for k, v in res_b.items())
    print(f"--> [{label} s={seed}] PPL={ppl:.4f} ({ppl-base_ppl:+.4f}) | {accs_str}", flush=True)

    del model, peft_m, base
    torch.cuda.empty_cache()
    out_d = {
        "stride": stride, "is_turbo": is_turbo, "seed": seed, "max_steps": max_steps,
        "general_ppl": ppl, "ppl_delta": round(ppl - base_ppl, 4),
        "buckets": res_b, "final_loss": round(last_loss, 5), "train_seconds": train_s,
    }
    out_d.update(extra)
    return out_d


def run_cot_model(
    model_id: str,
    core_start: int,
    core_end: int,
    seed: int,
    max_steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    buckets: dict,
    names: list[str],
    tokenizer,
    eval_hashes: set[str],
    base_ppl: float,
    device: torch.device,
    label: str,
) -> dict:
    set_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(range(core_start, core_end)),
        lora_dropout=0.0, bias="none",
    )
    model = get_peft_model(base, lora_cfg).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    rng = random.Random(seed * 100 + 7)
    t0 = time.perf_counter()
    micro_bs = max(1, batch_size // grad_accum)

    for step in range(1, max_steps + 1):
        model.train()
        depths = curriculum_depths(step, max_steps)
        opt.zero_grad(set_to_none=True)
        last_loss = 0.0
        for _ in range(grad_accum):
            exs = sample_online_batch_24(rng, micro_bs, depths, eval_hashes, num_nodes=24)
            fs, ls = [], []
            for ex in exs:
                pt, tt = format_cot_pair(ex, names, "ja")
                pids = tokenizer.encode(pt, add_special_tokens=True)
                tids = tokenizer.encode(tt, add_special_tokens=False) + [tokenizer.eos_token_id]
                fs.append(pids + tids); ls.append([-100] * len(pids) + tids)
            ml = max(len(s) for s in fs)
            x = torch.full((len(exs), ml), tokenizer.pad_token_id, dtype=torch.long)
            am = torch.zeros((len(exs), ml), dtype=torch.long)
            lbl = torch.full((len(exs), ml), -100, dtype=torch.long)
            for i, (s, l) in enumerate(zip(fs, ls)):
                x[i, : len(s)] = torch.tensor(s); am[i, : len(s)] = 1; lbl[i, : len(l)] = torch.tensor(l)
            x, am, lbl = x.to(device), am.to(device), lbl.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(input_ids=x, attention_mask=am, labels=lbl, use_cache=False).loss / grad_accum
            loss.backward()
            last_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 200 == 0 or step == max_steps:
            print(f"  [{label} s={seed}] step {step:4d}/{max_steps} loss={last_loss:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    train_s = round(time.perf_counter() - t0, 1)
    ppl = compute_general_ppl(lambda x, am: model(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_JA_TEXTS, device)
    res_b = eval_cot_buckets(model, buckets, names, tokenizer, device, max_new_tokens=96)
    accs_str = " | ".join(f"{k}:{v['accuracy']:.3f}({v['lat_ms']:.0f}ms)" for k, v in res_b.items())
    print(f"--> [{label} s={seed}] PPL={ppl:.4f} ({ppl-base_ppl:+.4f}) | {accs_str}", flush=True)
    del model, base
    torch.cuda.empty_cache()
    return {
        "seed": seed, "max_steps": max_steps, "general_ppl": ppl,
        "ppl_delta": round(ppl - base_ppl, 4), "buckets": res_b,
        "final_loss": round(last_loss, 5), "train_seconds": train_s,
    }


def aggregate_seeds(runs: list[dict], bucket_names: list[str]) -> dict:
    ppls = [r["general_ppl"] for r in runs]
    agg = {
        "n_seeds": len(runs),
        "ppl_mean": round(statistics.mean(ppls), 4),
        "ppl_std": round(statistics.pstdev(ppls), 4),
        "buckets": {},
    }
    for bn in bucket_names:
        accs = [r["buckets"][bn]["accuracy"] for r in runs]
        lats = [r["buckets"][bn]["lat_ms"] for r in runs]
        toks = [r["buckets"][bn]["mean_tokens"] for r in runs]
        agg["buckets"][bn] = {
            "acc_mean": round(statistics.mean(accs), 4),
            "acc_std": round(statistics.pstdev(accs), 4),
            "lat_ms_mean": round(statistics.mean(lats), 2),
            "tokens_mean": round(statistics.mean(toks), 2),
        }
    return agg


def main() -> None:
    p = argparse.ArgumentParser(description="Milestone 7: Scaling Law (0.5B vs 1.5B) & D=1..20 Cliff")
    p.add_argument("--n-per-bucket", type=int, default=80)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--skip-15b", action="store_true", default=False)
    p.add_argument("--out-dir", type=str, default="runs/m7_scaling_and_limits")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary: dict = {
        "args": vars(args),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "part_a_05b": {},
        "part_b_15b": {},
    }

    def _save():
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # =========================================================================
    # PART A: 3-Seed Rigor + D=1..20 Extreme-Depth Cliff on Qwen2.5-0.5B-Instruct
    # =========================================================================
    m05 = "Qwen/Qwen2.5-0.5B-Instruct"
    tok05 = AutoTokenizer.from_pretrained(m05)
    if tok05.pad_token is None: tok05.pad_token = tok05.eos_token
    tok05.padding_side = "right"
    names05, ids05 = select_ja_entities(tok05, k=24)
    print(f"[0.5B] 24 single-token JA names verified: {names05}", flush=True)

    buckets, counts, eval_hashes = make_splits(seed_base=7000, n_per_bucket=args.n_per_bucket, num_nodes=24)
    bucket_names = list(buckets.keys())
    print(f"Disjoint D=1..20 splits: {counts}", flush=True)

    base_ref = AutoModelForCausalLM.from_pretrained(m05, dtype=torch.bfloat16).to(device).eval()
    base_ppl_05 = compute_general_ppl(lambda x, am: base_ref(input_ids=x, attention_mask=am, use_cache=False).logits, tok05, GENERAL_JA_TEXTS, device)
    probe_enc_05 = tok05(GENERAL_JA_TEXTS[:2], padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        ref_probe_05 = base_ref(input_ids=probe_enc_05["input_ids"], attention_mask=probe_enc_05["attention_mask"], use_cache=False).logits.clone()
    del base_ref; torch.cuda.empty_cache()
    print(f"[0.5B] Base General JA PPL: {base_ppl_05:.4f}", flush=True)

    summary["part_a_05b"] = {
        "model_id": m05,
        "entity_names": names05,
        "split_counts": counts,
        "base_general_ppl": base_ppl_05,
        "full_cot_lora": None,
        "standard_warp2_seeds": [],
        "turbo_warp2_seeds": [],
    }

    print("\n=== Part A: full_cot_lora (seed=42, D=1..20) ===", flush=True)
    summary["part_a_05b"]["full_cot_lora"] = run_cot_model(
        m05, 8, 16, 42, args.max_steps, 16, 1, 3e-4, buckets, names05, tok05, eval_hashes, base_ppl_05, device, "0.5B_cot"
    )
    _save()

    for sd in (42, 123, 456):
        print(f"\n=== Part A: seed={sd} standard_warp2 & turbo_warp2 ===", flush=True)
        sw = run_warp_model(m05, 8, 16, sd, 2, False, args.max_steps, 16, 1, 3e-4, buckets, names05, ids05, tok05, eval_hashes, base_ppl_05, probe_enc_05, ref_probe_05, device, "0.5B_std_w2")
        summary["part_a_05b"]["standard_warp2_seeds"].append(sw)
        _save()
        tw = run_warp_model(m05, 8, 16, sd, 2, True, args.max_steps, 16, 1, 3e-4, buckets, names05, ids05, tok05, eval_hashes, base_ppl_05, probe_enc_05, ref_probe_05, device, "0.5B_turbo_w2")
        summary["part_a_05b"]["turbo_warp2_seeds"].append(tw)
        _save()

    summary["part_a_05b"]["standard_warp2_agg"] = aggregate_seeds(summary["part_a_05b"]["standard_warp2_seeds"], bucket_names)
    summary["part_a_05b"]["turbo_warp2_agg"] = aggregate_seeds(summary["part_a_05b"]["turbo_warp2_seeds"], bucket_names)

    # Geometric compounding fit p_hop from OOD (mean D=6.5 -> 4 steps)
    tw_id_acc = summary["part_a_05b"]["turbo_warp2_agg"]["buckets"]["id_1_4"]["acc_mean"]
    tw_ood_acc = summary["part_a_05b"]["turbo_warp2_agg"]["buckets"]["ood_5_8"]["acc_mean"]
    p_hop_est = tw_ood_acc ** (1.0 / 3.5) if tw_ood_acc > 0 else 0.0
    summary["part_a_05b"]["geometric_fit"] = {
        "p_hop_est_from_ood": round(p_hop_est, 4),
        "predicted_by_bucket": {
            "id_1_4": round(p_hop_est ** 1.5, 4),
            "ood_5_8": round(p_hop_est ** 3.5, 4),
            "ext1_9_12": round(p_hop_est ** 5.5, 4),
            "ext2_13_16": round(p_hop_est ** 7.5, 4),
            "ext3_17_20": round(p_hop_est ** 9.5, 4),
        },
        "observed_by_bucket": {bn: summary["part_a_05b"]["turbo_warp2_agg"]["buckets"][bn]["acc_mean"] for bn in bucket_names},
    }
    _save()

    # =========================================================================
    # PART B: Scale-Up to Qwen/Qwen2.5-1.5B-Instruct (or 0.5B turbo_warp3 1600-step fallback)
    # =========================================================================
    if not args.skip_15b:
        m15 = "Qwen/Qwen2.5-1.5B-Instruct"
        try:
            print(f"\n=== Part B: Loading {m15} (28L, Core layers[9..19]) ===", flush=True)
            tok15 = AutoTokenizer.from_pretrained(m15)
            if tok15.pad_token is None: tok15.pad_token = tok15.eos_token
            tok15.padding_side = "right"
            names15, ids15 = select_ja_entities(tok15, k=24)

            base_ref15 = AutoModelForCausalLM.from_pretrained(m15, dtype=torch.bfloat16).to(device).eval()
            n_layers_15 = len(base_ref15.model.layers)
            base_ppl_15 = compute_general_ppl(lambda x, am: base_ref15(input_ids=x, attention_mask=am, use_cache=False).logits, tok15, GENERAL_JA_TEXTS, device)
            probe_enc_15 = tok15(GENERAL_JA_TEXTS[:2], padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                ref_probe_15 = base_ref15(input_ids=probe_enc_15["input_ids"], attention_mask=probe_enc_15["attention_mask"], use_cache=False).logits.clone()
            del base_ref15; torch.cuda.empty_cache()
            print(f"[1.5B] Loaded ({n_layers_15}L)! Base General JA PPL: {base_ppl_15:.4f}", flush=True)

            summary["part_b_15b"] = {
                "status": "completed",
                "model_id": m15,
                "n_layers": n_layers_15,
                "core_range": [9, 19],
                "base_general_ppl": base_ppl_15,
            }
            # Use batch_size=16 with grad_accum=2 (micro_bs=8) for safe, fast memory usage on 1.5B
            summary["part_b_15b"]["full_cot_lora"] = run_cot_model(
                m15, 9, 19, 42, args.max_steps, 16, 2, 3e-4, buckets, names15, tok15, eval_hashes, base_ppl_15, device, "1.5B_cot"
            )
            _save()
            summary["part_b_15b"]["standard_warp2"] = run_warp_model(
                m15, 9, 19, 42, 2, False, args.max_steps, 16, 2, 3e-4, buckets, names15, ids15, tok15, eval_hashes, base_ppl_15, probe_enc_15, ref_probe_15, device, "1.5B_std_w2"
            )
            _save()
            summary["part_b_15b"]["turbo_warp2"] = run_warp_model(
                m15, 9, 19, 42, 2, True, args.max_steps, 16, 2, 3e-4, buckets, names15, ids15, tok15, eval_hashes, base_ppl_15, probe_enc_15, ref_probe_15, device, "1.5B_turbo_w2"
            )
            _save()
            summary["part_b_15b"]["turbo_warp3"] = run_warp_model(
                m15, 9, 19, 42, 3, True, args.max_steps, 16, 2, 3e-4, buckets, names15, ids15, tok15, eval_hashes, base_ppl_15, probe_enc_15, ref_probe_15, device, "1.5B_turbo_w3"
            )
            _save()
        except Exception as e:
            print(f"[Part B WARNING] Qwen2.5-1.5B failed ({type(e).__name__}: {e}). Running 0.5B turbo_warp3 1600-step ablation fallback!", flush=True)
            summary["part_b_15b"] = {
                "status": "fallback_05b_warp3_1600",
                "error": f"{type(e).__name__}: {e}",
                "ablation_05b_turbo_warp3_1600": run_warp_model(
                    m05, 8, 16, 42, 3, True, 1600, 16, 1, 3e-4, buckets, names05, ids05, tok05, eval_hashes, base_ppl_05, probe_enc_05, ref_probe_05, device, "0.5B_turbo_w3_1600"
                ),
            }
            _save()
    else:
        summary["part_b_15b"] = {
            "status": "skipped_by_flag_ran_05b_warp3_1600",
            "ablation_05b_turbo_warp3_1600": run_warp_model(
                m05, 8, 16, 42, 3, True, 1600, 16, 1, 3e-4, buckets, names05, ids05, tok05, eval_hashes, base_ppl_05, probe_enc_05, ref_probe_05, device, "0.5B_turbo_w3_1600"
            ),
        }
        _save()

    print(f"\nSaved complete Milestone 7 summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
