"""Milestone 9: Adaptive Multi-Mode Auto-Warp (OFF / K=1 / K=2 in ONE Unified Model).

ONE `ZeroForgettingTurboLM` + ONE 58.5K Pass-0 `TurboModeRouter` on `Qwen/Qwen2.5-0.5B-Instruct`
autonomously chooses the right execution mode per query:
  - Mode 0 (General JA)        -> T=1 (unmodified base, 0.000000 bitwise diff, +0.0000 PPL)
  - Mode 1 (Stateful Arith)    -> K=1, T=2 (lightweight 1-hop step-by-step arithmetic!)
  - Mode 2 (Pointer Chasing)   -> K=2, T=3 (2-hop compressed jump across D=1..20 + paraphrases!)

Directly compares against M6 Part B (`MT Arith K=2`: 25.8% OOD / 13.3% EXT),
M6 `full_cot_lora` (836.7 / 1212.6 ms), and M8 (`robust_turbo_warp2` EXT3: 90.0 ± 2.7%).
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

from looped_slm.auto_turbo import AutoTurboLM
from looped_slm.tasks.arithmetic_ja import (
    build_stateful_arith_warp_prompt_ids,
    generate_stateful_arith_split,
    verify_disjoint_stateful_arith_splits,
)
from looped_slm.tasks.ja_templates import (
    EVAL_TEMPLATE_HARD_NEG,
    STANDARD_TEMPLATE,
    TRAIN_PTR_TEMPLATES,
    TRAIN_TEMPLATE_HARD_NEG,
    UNSEEN_PTR_TEMPLATES,
    PromptTemplate,
    build_templated_warp_prompt_ids,
)
from looped_slm.tasks.pointer_chasing import generate_pointer_split
from looped_slm.trainer import set_seed
from looped_slm.turbo import ZeroForgettingTurboLM
from run_m2_turbo_vs_cot import GENERAL_JA_TEXTS, compute_general_ppl
from run_m3_auto_turbo_ja import (
    EVAL_GENERAL_HARD_NEG,
    EVAL_GENERAL_NORMAL,
    TRAIN_GENERAL_HARD_NEG,
    TRAIN_GENERAL_NORMAL,
)
from run_m4_hybrid_warp_ja import parse_warp_sink_token
from run_m5_auto_warp_kv_ja import EVAL_ROUTE_HARD_NEG, TRAIN_ROUTE_HARD_NEG
from run_m6_generalization_ja import (
    EVAL_ARITH_HARD_NEG,
    TRAIN_ARITH_HARD_NEG,
    arith_curriculum,
    encode_stateful_arith_warp_batch,
    sample_stateful_arith_batch,
    select_digit_token_ids,
)
from run_m7_scaling_and_limits import classify_warp_error, make_splits, select_ja_entities
from run_m8_robust_warp_ja import (
    encode_multi_template_warp_batch,
    sample_robust_batch,
    weighted_ce,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Milestone 9: Adaptive Multi-Mode Auto-Warp (OFF/K=1/K=2)")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--core-start", type=int, default=8)
    p.add_argument("--core-end", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=1600)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out-dir", type=str, default="runs/m9_adaptive_mode_qwen05b_ja")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir) / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    eos_id = tokenizer.eos_token_id

    names24, ids24 = select_ja_entities(tokenizer, k=24)
    names16, ids16 = names24[:16], ids24[:16]
    digit_tok_ids = select_digit_token_ids(tokenizer)

    # Disjoint Pointer Chasing splits (exact M7/M8 splits)
    p_buckets, p_counts, p_hashes = make_splits(seed_base=7000, n_per_bucket=80, num_nodes=24)
    # Disjoint Stateful Arithmetic splits (exact M6 splits)
    a_id = generate_stateful_arith_split(120, [2, 3, 4, 5], args.seed * 10 + 31, num_nodes=16)
    ah1 = {e.canonical_hash for e in a_id}
    a_ood = generate_stateful_arith_split(120, [6, 7, 8, 9], args.seed * 10 + 32, num_nodes=16, exclude_hashes=ah1)
    ah2 = ah1 | {e.canonical_hash for e in a_ood}
    a_ext = generate_stateful_arith_split(120, [10, 11, 12, 13], args.seed * 10 + 33, num_nodes=16, exclude_hashes=ah2)
    a_counts = verify_disjoint_stateful_arith_splits(a_id=a_id, a_ood=a_ood, a_ext=a_ext)
    a_hashes = ah2 | {e.canonical_hash for e in a_ext}
    print(f"Disjoint Pointer: {p_counts} | Arith: {a_counts}", flush=True)

    # Base PPL & probe logits
    set_seed(args.seed)
    base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(range(args.core_start, args.core_end)),
        lora_dropout=0.0,
        bias="none",
    )
    peft_m = get_peft_model(base, lora_cfg)
    turbo = ZeroForgettingTurboLM(peft_m, core_start=args.core_start, core_end=args.core_end, preserve_manifold_norm=True).to(device)
    auto_m = AutoTurboLM(turbo, router_bottleneck=64, num_modes=3).to(device)

    turbo.eval()
    base_ppl = compute_general_ppl(lambda x, am: turbo(x, attention_mask=am, num_loops=1)["logits"], tokenizer, GENERAL_JA_TEXTS, device)
    probe_enc = tokenizer(GENERAL_JA_TEXTS[:2], padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        ref_probe = turbo(probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], num_loops=1)["logits"].clone()
    print(f"Base General JA PPL: {base_ppl:.4f}", flush=True)

    # =========================================================================
    # Stage 1: Joint Multi-Mode Core Training (1600 steps: odd=PTR K=2, even=ARITH K=1)
    # =========================================================================
    tparams = [p_ for p_ in turbo.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(tparams, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.max_steps, eta_min=3e-5)
    p_rng = random.Random(args.seed * 100 + 7)
    a_rng = random.Random(args.seed * 100 + 31)
    t0 = time.perf_counter()
    print(f"\n=== Stage 1: Joint Multi-Mode Training ({args.max_steps} steps: odd=PTR K=2/T=3, even=ARITH K=1/T=2) ===", flush=True)

    stage1_ptr_end = args.max_steps // 4
    for step in range(1, args.max_steps + 1):
        turbo.train()
        use_arith = (step % 2 == 0)
        if use_arith:
            depths = arith_curriculum(step, args.max_steps)
            exs = sample_stateful_arith_batch(a_rng, args.batch_size, depths, a_hashes)
            x, am, cm, ft, st = encode_stateful_arith_warp_batch(exs, names16, ids16, digit_tok_ids, tokenizer, stride=1)
            num_loops, stride, eos_w = 2, 1, 0.50
        else:
            if step <= stage1_ptr_end:
                depths, fill_p = [1, 2, 3], 0.0
            else:
                depths, fill_p = [1, 2, 3, 4], 0.50
            exs, tmpls = sample_robust_batch(p_rng, args.batch_size, depths, p_hashes, fill_prob=fill_p)
            x, am, cm, ft, st = encode_multi_template_warp_batch(exs, names24, ids24, tokenizer, tmpls, stride=2)
            num_loops, stride, eos_w = 3, 2, 0.35

        x, am, cm, ft, st = x.to(device), am.to(device), cm.to(device), ft.to(device), st.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = turbo(x, attention_mask=am, num_loops=num_loops, return_all_steps=True)
            floss = weighted_ce(out["logits"][cm], ft, eos_id, eos_w)
            sloss = sum(weighted_ce(out["all_logits"][t][cm], st[:, t - 1], eos_id, eos_w) for t in range(1, num_loops)) / stride
            loss = 0.5 * floss + 0.5 * sloss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tparams, 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == args.max_steps:
            tag = "ARITH K=1" if use_arith else "PTR   K=2"
            print(f"  [{tag}] step {step:4d}/{args.max_steps} D={depths} loss={loss.item():.4f} (fl={floss.item():.4f} sl={sloss.item():.4f}) ({time.perf_counter()-t0:.1f}s)", flush=True)

    train_s = round(time.perf_counter() - t0, 1)

    # Verify bitwise T=1 zero-forgetting BEFORE enabling fast inference
    turbo.eval()
    with torch.no_grad():
        post_t1 = turbo(probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], num_loops=1)["logits"]
        max_diff = float((ref_probe - post_t1).abs().max().item())

    # =========================================================================
    # Stage 2: 3-Class Pass-0 TurboModeRouter (OFF / K=1 / K=2)
    # =========================================================================
    router_params_n = sum(p_.numel() for p_ in auto_m.mode_router.parameters())
    print(f"\n=== Stage 2: Training 3-Class TurboModeRouter ({router_params_n:,} params) ===", flush=True)
    neg_all = TRAIN_GENERAL_NORMAL + TRAIN_GENERAL_HARD_NEG + TRAIN_ROUTE_HARD_NEG + TRAIN_TEMPLATE_HARD_NEG + TRAIN_ARITH_HARD_NEG
    r_arith_exs = generate_stateful_arith_split(120, [2, 3, 4, 5], 9031, num_nodes=16, exclude_hashes=a_hashes)
    r_ptr_exs = generate_pointer_split(120, [1, 2, 3, 4], 9042, num_nodes=24, exclude_hashes=p_hashes)

    auto_m.eval()
    h_list, y_list = [], []
    with torch.no_grad():
        # Mode 0: General JA (73 prompts incl. all hard negatives)
        for txt in neg_all:
            enc = tokenizer(txt, return_tensors="pt").to(device)
            h0_q, *_ = auto_m.extract_pass0_state(enc["input_ids"], enc["attention_mask"])
            h_list.append(h0_q.float().cpu())
            y_list.append(0)
        # Mode 1: Stateful Arithmetic (K=1, T=2)
        for ex in r_arith_exs:
            pids_a = build_stateful_arith_warp_prompt_ids(ex, names16, ids16, digit_tok_ids, tokenizer)
            x = torch.tensor([pids_a], dtype=torch.long, device=device)
            h0_q, *_ = auto_m.extract_pass0_state(x, None)
            h_list.append(h0_q.float().cpu())
            y_list.append(1)
        # Mode 2: Pointer Chasing across all 6 training templates (K=2, T=3)
        for i_ex, ex in enumerate(r_ptr_exs):
            tmpl = TRAIN_PTR_TEMPLATES[i_ex % len(TRAIN_PTR_TEMPLATES)]
            pids_p = build_templated_warp_prompt_ids(ex, names24, ids24, tokenizer, tmpl)
            x = torch.tensor([pids_p], dtype=torch.long, device=device)
            h0_q, *_ = auto_m.extract_pass0_state(x, None)
            h_list.append(h0_q.float().cpu())
            y_list.append(2)

    H_tr = torch.cat(h_list, dim=0).to(device)
    Y_tr = torch.tensor(y_list, dtype=torch.long, device=device)
    r_opt = torch.optim.AdamW(auto_m.mode_router.parameters(), lr=2e-3, weight_decay=0.05)
    for _ in range(250):
        auto_m.mode_router.train()
        r_opt.zero_grad(set_to_none=True)
        r_loss = F.cross_entropy(auto_m.mode_router(H_tr), Y_tr)
        r_loss.backward()
        r_opt.step()
    auto_m.eval()
    with torch.no_grad():
        tr_acc = (auto_m.mode_router(H_tr).argmax(dim=-1) == Y_tr).float().mean().item()
    print(f"  [ModeRouter] 250 epochs: loss={r_loss.item():.5f} train_acc={tr_acc:.4f} (M0={len(neg_all)}, M1=120, M2=120)", flush=True)

    # Save unified checkpoint
    ckpt_path = out_dir / "adaptive_mode_adapters.pt"
    torch.save(
        {k: v.detach().cpu() for k, v in auto_m.state_dict().items() if ("lora_" in k or "turbo_adapter" in k or "mode_router" in k)},
        ckpt_path,
    )
    print(f"  Saved unified checkpoint to {ckpt_path}", flush=True)

    # =========================================================================
    # Stage 3: Full End-to-End Evaluation (Fast Merged-Core KV-Cache)
    # =========================================================================
    print("\n=== Stage 3: End-to-End Evaluation (OFF / K=1 / K=2) ===", flush=True)
    # General JA PPL routed autonomously via ModeRouter
    ppl_non0 = 0
    def _mode_ppl_fn(x, am):
        nonlocal ppl_non0
        h0_q, *_ = auto_m.extract_pass0_state(x, am)
        m_id = int(auto_m.mode_router(h0_q).argmax(dim=-1)[0].item())
        if m_id != 0:
            ppl_non0 += 1
        return turbo(x, attention_mask=am, num_loops=(1 if m_id == 0 else (2 if m_id == 1 else 3)))["logits"]
    auto_ppl = compute_general_ppl(_mode_ppl_fn, tokenizer, GENERAL_JA_TEXTS, device)
    print(f"  General JA PPL: {auto_ppl:.4f} (base={base_ppl:.4f}, delta={auto_ppl-base_ppl:+.4f}, non_mode0={ppl_non0}/8, T=1 diff={max_diff:.6f})", flush=True)

    turbo.enable_fast_inference()
    # Warmup
    for txt in EVAL_GENERAL_NORMAL[:3]:
        enc = tokenizer(txt, return_tensors="pt").to(device)
        _ = auto_m.generate_adaptive_mode_warp(enc["input_ids"], eos_id, use_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # 1. 46 strictly unseen General JA prompts (expects Mode 0!)
    gen_groups = [
        ("normal", EVAL_GENERAL_NORMAL),
        ("ptr_hard", EVAL_GENERAL_HARD_NEG),
        ("route_hard", EVAL_ROUTE_HARD_NEG),
        ("template_hard", EVAL_TEMPLATE_HARD_NEG),
        ("arith_hard", EVAL_ARITH_HARD_NEG),
    ]
    gen_stats = {}
    gen_fp_total = 0
    gen_lats_all = []
    for gn, texts in gen_groups:
        fp = 0
        mode_hist = {0: 0, 1: 0, 2: 0}
        lats = []
        for txt in texts:
            enc = tokenizer(txt, return_tensors="pt").to(device)
            if device.type == "cuda": torch.cuda.synchronize()
            t1 = time.perf_counter()
            res = auto_m.generate_adaptive_mode_warp(enc["input_ids"], eos_id, use_cache=True)
            if device.type == "cuda": torch.cuda.synchronize()
            dt = (time.perf_counter() - t1) * 1000.0
            lats.append(dt)
            gen_lats_all.append(dt)
            mode_hist[res["mode_id"]] += 1
            if res["mode_id"] != 0:
                fp += 1
        gen_fp_total += fp
        gen_stats[gn] = {"n": len(texts), "fp": fp, "mode_hist": mode_hist, "mean_lat_ms": round(sum(lats) / len(lats), 2)}
        print(f"  General {gn:14s}: FP={fp}/{len(texts)} {mode_hist} | lat={sum(lats)/len(lats):.2f} ms", flush=True)

    # 2. Pointer Chasing D=1..20 (expects Mode 2!)
    def _eval_ptr_bucket(exs, tmpl: PromptTemplate, n_lat: int = 25):
        cor = 0
        mode_hist = {0: 0, 1: 0, 2: 0}
        toks, lats = [], []
        errs = {"early_eos": 0, "off_chain_hop": 0, "max_tokens_hit": 0}
        for i, ex in enumerate(exs):
            x = torch.tensor([build_templated_warp_prompt_ids(ex, names24, ids24, tokenizer, tmpl)], dtype=torch.long, device=device)
            if i < n_lat:
                if device.type == "cuda": torch.cuda.synchronize()
                t1 = time.perf_counter()
                res = auto_m.generate_adaptive_mode_warp(x, eos_id, use_cache=True)
                if device.type == "cuda": torch.cuda.synchronize()
                lats.append((time.perf_counter() - t1) * 1000.0)
            else:
                res = auto_m.generate_adaptive_mode_warp(x, eos_id, use_cache=True)
            mode_hist[res["mode_id"]] += 1
            ok = int(parse_warp_sink_token(res["generated_ids"], eos_id) == ids24[ex.sink])
            cor += ok
            toks.append(res["n_tokens"])
            if not ok:
                errs[classify_warp_error(res["generated_ids"], ex, ids24, eos_id, 24)] += 1
        return {
            "accuracy": round(cor / len(exs), 4),
            "mode2_rate": round(mode_hist[2] / len(exs), 4),
            "mode_hist": mode_hist,
            "mean_tokens": round(sum(toks) / len(toks), 2),
            "lat_ms": round(sum(lats) / max(1, len(lats)), 2),
            "errors": errs,
            "_raw_lats": lats,
        }

    ptr_res = {}
    for bn, exs in p_buckets.items():
        r = _eval_ptr_bucket(exs, STANDARD_TEMPLATE)
        ptr_res[bn] = r
        print(f"  Pointer {bn:10s}: acc={r['accuracy']:.4f} | mode2={100*r['mode2_rate']:.1f}% {r['mode_hist']} | toks={r['mean_tokens']:.2f} | lat={r['lat_ms']:.1f}ms | e={r['errors']['early_eos']}", flush=True)

    # 3. Unseen Paraphrase Templates (expects Mode 2!)
    para_res = {}
    for tmpl in UNSEEN_PTR_TEMPLATES:
        rid = _eval_ptr_bucket(p_buckets["id_1_4"], tmpl)
        rood = _eval_ptr_bucket(p_buckets["ood_5_8"], tmpl)
        para_res[tmpl.name] = {
            "id_1_4": {k: v for k, v in rid.items() if k != "_raw_lats"},
            "ood_5_8": {k: v for k, v in rood.items() if k != "_raw_lats"},
        }
        print(f"  Unseen [{tmpl.name:10s}]: mode2(ID={100*rid['mode2_rate']:.1f}%, OOD={100*rood['mode2_rate']:.1f}%) | acc(ID={rid['accuracy']:.4f}, OOD={rood['accuracy']:.4f})", flush=True)

    # 4. Stateful Arithmetic (expects Mode 1!)
    def _eval_arith_bucket(exs, n_lat: int = 40):
        cor = 0
        mode_hist = {0: 0, 1: 0, 2: 0}
        toks, lats = [], []
        d_c: dict[int, int] = {}; d_t: dict[int, int] = {}
        for i, ex in enumerate(exs):
            x = torch.tensor([build_stateful_arith_warp_prompt_ids(ex, names16, ids16, digit_tok_ids, tokenizer)], dtype=torch.long, device=device)
            if i < n_lat:
                if device.type == "cuda": torch.cuda.synchronize()
                t1 = time.perf_counter()
                res = auto_m.generate_adaptive_mode_warp(x, eos_id, use_cache=True)
                if device.type == "cuda": torch.cuda.synchronize()
                lats.append((time.perf_counter() - t1) * 1000.0)
            else:
                res = auto_m.generate_adaptive_mode_warp(x, eos_id, use_cache=True)
            mode_hist[res["mode_id"]] += 1
            ok = int(parse_warp_sink_token(res["generated_ids"], eos_id) == digit_tok_ids[ex.final_val])
            cor += ok
            toks.append(res["n_tokens"])
            d_t[ex.depth] = d_t.get(ex.depth, 0) + 1
            d_c[ex.depth] = d_c.get(ex.depth, 0) + ok
        return {
            "accuracy": round(cor / len(exs), 4),
            "mode1_rate": round(mode_hist[1] / len(exs), 4),
            "mode_hist": mode_hist,
            "mean_tokens": round(sum(toks) / len(toks), 2),
            "lat_ms": round(sum(lats) / max(1, len(lats)), 2),
            "by_depth": {str(d): round(d_c[d] / d_t[d], 4) for d in sorted(d_t)},
            "_raw_lats": lats,
        }

    ar_id = _eval_arith_bucket(a_id)
    ar_ood = _eval_arith_bucket(a_ood)
    ar_ext = _eval_arith_bucket(a_ext)
    for label, r in [("a_id", ar_id), ("a_ood", ar_ood), ("a_ext", ar_ext)]:
        print(f"  Arith   {label:10s}: acc={r['accuracy']:.4f} | mode1={100*r['mode1_rate']:.1f}% {r['mode_hist']} | toks={r['mean_tokens']:.2f} | lat={r['lat_ms']:.1f}ms | {r['by_depth']}", flush=True)

    # 5. 3-Workload Mixed Latency (16 Gen + 16 Ptr [8 OOD + 8 EXT1] + 16 Arith [8 OOD + 8 EXT])
    mix_lats = gen_lats_all[:16] + ptr_res["ood_5_8"]["_raw_lats"][:8] + ptr_res["ext1_9_12"]["_raw_lats"][:8] + ar_ood["_raw_lats"][:8] + ar_ext["_raw_lats"][:8]
    mix_mean = round(sum(mix_lats) / len(mix_lats), 2)
    print(f"  3-Workload Mixed Mean Latency (48 queries): {mix_mean:.2f} ms/q", flush=True)

    # Strip raw latency lists before saving JSON
    ptr_clean = {k: {kk: vv for kk, vv in v.items() if kk != "_raw_lats"} for k, v in ptr_res.items()}
    ar_clean = {
        "a_id": {k: v for k, v in ar_id.items() if k != "_raw_lats"},
        "a_ood": {k: v for k, v in ar_ood.items() if k != "_raw_lats"},
        "a_ext": {k: v for k, v in ar_ext.items() if k != "_raw_lats"},
    }

    summary = {
        "args": vars(args),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "router_params": router_params_n,
        "train_seconds": train_s,
        "base_general_ppl": base_ppl,
        "auto_ppl": auto_ppl,
        "auto_ppl_delta": round(auto_ppl - base_ppl, 4),
        "auto_ppl_non_mode0": ppl_non0,
        "post_train_t1_max_logit_diff": max_diff,
        "general_46_fp": gen_fp_total,
        "general_groups": gen_stats,
        "pointer": ptr_clean,
        "paraphrase": para_res,
        "arithmetic": ar_clean,
        "mixed_3workload_48_ms": mix_mean,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    turbo.disable_fast_inference()
    print(f"\nSaved Milestone 9 summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
