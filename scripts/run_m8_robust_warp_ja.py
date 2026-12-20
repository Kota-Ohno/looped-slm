"""Milestone 8: Polishing Paraphrase Generalization & Eliminating `early_eos` on D=1..20.

Directly comparable to M5 (`para_m5`: 16.7%) and M7 (0.5B 3-seed `EXT3`: 61.3 ± 23.3%).
Applies 3 principled training interventions to `ZeroForgettingTurboLM` (`turbo_warp2`, K=2, T=3):
  1. Multi-template diversity: 6 Japanese training templates (zero overlap with 3 unseen eval templates).
  2. Rule-density coverage (0 depth leakage): `fill_distractors=True` on 50% of stage-2/3 batches
     while queried depth stays strictly in [1..4].
  3. Balanced `<EOS>` calibration (`eos_weight=0.35`) on both `floss` and `sloss`, plus cosine LR.

Part A: 3-seed statistical rigor (`seed=42, 123, 456`) on `D=1..20` + 3 unseen paraphrase templates.
Part B: Integrated `AutoTurboLM` Entry Router check (`seed=42`) on 36 unseen General JA prompts,
        General JA PPL, all 3 unseen paraphrase templates, and `D=1..20`.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from looped_slm.auto_turbo import AutoTurboLM
from looped_slm.tasks.ja_templates import (
    EVAL_TEMPLATE_HARD_NEG,
    STANDARD_TEMPLATE,
    TRAIN_PTR_TEMPLATES,
    TRAIN_TEMPLATE_HARD_NEG,
    UNSEEN_PTR_TEMPLATES,
    PromptTemplate,
    build_templated_warp_prompt_ids,
)
from looped_slm.tasks.pointer_chasing import _sample_pointer_example, generate_pointer_split
from looped_slm.trainer import set_seed
from looped_slm.turbo import ZeroForgettingTurboLM
from run_m2_turbo_vs_cot import GENERAL_JA_TEXTS, compute_general_ppl, get_chain
from run_m3_auto_turbo_ja import (
    EVAL_GENERAL_HARD_NEG,
    EVAL_GENERAL_NORMAL,
    TRAIN_GENERAL_HARD_NEG,
    TRAIN_GENERAL_NORMAL,
)
from run_m4_hybrid_warp_ja import build_warp_checkpoints, parse_warp_sink_token
from run_m5_auto_warp_kv_ja import EVAL_ROUTE_HARD_NEG, TRAIN_ROUTE_HARD_NEG
from run_m7_scaling_and_limits import classify_warp_error, make_splits, select_ja_entities


def weighted_ce(logits: torch.Tensor, targets: torch.Tensor, eos_id: int, eos_weight: float) -> torch.Tensor:
    per_tok = F.cross_entropy(logits, targets, reduction="none")
    weights = torch.where(targets == eos_id, eos_weight, 1.0)
    return (per_tok * weights).sum() / weights.sum().clamp_min(1e-6)


def encode_multi_template_warp_batch(
    examples,
    names: list[str],
    name_tok_ids: list[int],
    tokenizer,
    templates: list[PromptTemplate],
    stride: int = 2,
):
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    seqs, ckpt_positions, flat_final, flat_shape = [], [], [], []

    for ex, tmpl in zip(examples, templates):
        chain = get_chain(ex)
        ckpt_idx = build_warp_checkpoints(chain, stride)
        prompt_ids = build_templated_warp_prompt_ids(ex, names, name_tok_ids, tokenizer, tmpl)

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

    for i, (s, pl) in enumerate(zip(seqs, ckpt_positions)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, : len(s)] = 1
        for p in pl:
            ckpt_mask[i, p] = True

    return (
        input_ids,
        attn_mask,
        ckpt_mask,
        torch.tensor(flat_final, dtype=torch.long),
        torch.tensor(flat_shape, dtype=torch.long),
    )


def sample_robust_batch(rng: random.Random, batch_size: int, depths: list[int], eval_hashes: set[str], fill_prob: float):
    exs = []
    tmpls = []
    while len(exs) < batch_size:
        d = rng.choice(depths)
        fill = rng.random() < fill_prob
        ex = _sample_pointer_example(
            rng, depth=d, num_nodes=24, num_distractor_chains=2, fill_distractors=fill
        )
        if ex is not None and ex.canonical_hash not in eval_hashes:
            exs.append(ex)
            tmpls.append(rng.choice(TRAIN_PTR_TEMPLATES))
    return exs, tmpls


@torch.no_grad()
def eval_template_split(
    model,
    exs,
    names: list[str],
    name_tok_ids: list[int],
    tokenizer,
    template: PromptTemplate,
    device: torch.device,
    is_auto: bool = False,
    max_new_tokens: int = 24,
    n_latency: int = 25,
) -> dict:
    model.eval()
    eos_id = tokenizer.eos_token_id
    for ex in exs[:2]:
        x = torch.tensor([build_templated_warp_prompt_ids(ex, names, name_tok_ids, tokenizer, template)], dtype=torch.long, device=device)
        if is_auto:
            _ = model.generate_auto_warp(x, eos_id, num_loops=3, max_new_tokens_on=max_new_tokens, max_new_tokens_off=1, use_cache=True)
        else:
            _ = model.generate_warp(x, eos_id, num_loops=3, max_new_tokens=max_new_tokens, use_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    cor = recall = 0
    toks = []
    lat_tot = 0.0
    lat_n = min(n_latency, len(exs))
    err_counts = {"early_eos": 0, "off_chain_hop": 0, "max_tokens_hit": 0}
    d_c: dict[int, int] = {}
    d_t: dict[int, int] = {}

    for i, ex in enumerate(exs):
        x = torch.tensor([build_templated_warp_prompt_ids(ex, names, name_tok_ids, tokenizer, template)], dtype=torch.long, device=device)
        if i < lat_n:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if is_auto:
                res = model.generate_auto_warp(x, eos_id, num_loops=3, max_new_tokens_on=max_new_tokens, max_new_tokens_off=1, use_cache=True)
                gen_ids, n_tok, act = res["generated_ids"], res["n_tokens"], bool(res["turbo_activated"])
            else:
                gen_ids, n_tok = model.generate_warp(x, eos_id, num_loops=3, max_new_tokens=max_new_tokens, use_cache=True)
                act = True
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_tot += (time.perf_counter() - t0) * 1000.0
        else:
            if is_auto:
                res = model.generate_auto_warp(x, eos_id, num_loops=3, max_new_tokens_on=max_new_tokens, max_new_tokens_off=1, use_cache=True)
                gen_ids, n_tok, act = res["generated_ids"], res["n_tokens"], bool(res["turbo_activated"])
            else:
                gen_ids, n_tok = model.generate_warp(x, eos_id, num_loops=3, max_new_tokens=max_new_tokens, use_cache=True)
                act = True

        ok = int(parse_warp_sink_token(gen_ids, eos_id) == name_tok_ids[ex.sink])
        cor += ok
        recall += int(act)
        toks.append(n_tok)
        if not ok:
            err_counts[classify_warp_error(gen_ids, ex, name_tok_ids, eos_id, max_new_tokens)] += 1
        d_t[ex.depth] = d_t.get(ex.depth, 0) + 1
        d_c[ex.depth] = d_c.get(ex.depth, 0) + ok

    return {
        "accuracy": round(cor / len(exs), 4),
        "recall": round(recall / len(exs), 4),
        "mean_tokens": round(sum(toks) / len(toks), 2),
        "lat_ms": round(lat_tot / max(1, lat_n), 2),
        "errors": err_counts,
        "by_depth": {str(d): round(d_c[d] / d_t[d], 4) for d in sorted(d_t)},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Milestone 8: Paraphrase Generalization & early_eos Fix")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--core-start", type=int, default=8)
    p.add_argument("--core-end", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eos-weight", type=float, default=0.35)
    p.add_argument("--fill-prob", type=float, default=0.50)
    p.add_argument("--n-per-bucket", type=int, default=80)
    p.add_argument("--seeds", type=str, default="42,123,456")
    p.add_argument("--out-dir", type=str, default="runs/m8_robust_warp_qwen05b_ja")
    args = p.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    eos_id = tokenizer.eos_token_id

    names, name_tok_ids = select_ja_entities(tokenizer, k=24)
    buckets, counts, eval_hashes = make_splits(seed_base=7000, n_per_bucket=args.n_per_bucket, num_nodes=24)
    bucket_names = list(buckets.keys())
    print(f"24 JA entities OK | Disjoint D=1..20 splits: {counts}", flush=True)
    print(f"Train templates: {[t.name for t in TRAIN_PTR_TEMPLATES]} | Unseen eval: {[t.name for t in UNSEEN_PTR_TEMPLATES]}", flush=True)

    # Base PPL & reference probe logits
    base_ref = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16).to(device).eval()
    base_ppl = compute_general_ppl(lambda x, am: base_ref(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_JA_TEXTS, device)
    probe_enc = tokenizer(GENERAL_JA_TEXTS[:2], padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        ref_probe = base_ref(input_ids=probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], use_cache=False).logits.clone()
    del base_ref
    torch.cuda.empty_cache()
    print(f"Base General JA PPL: {base_ppl:.4f}", flush=True)

    summary: dict = {
        "args": vars(args),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "base_general_ppl": base_ppl,
        "split_counts": counts,
        "seeds": [],
        "agg_standard": {},
        "agg_paraphrase": {},
        "part_b_auto_router": {},
    }

    def _save():
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(range(args.core_start, args.core_end)),
        lora_dropout=0.0,
        bias="none",
    )

    for sd in seeds:
        set_seed(sd)
        base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
        peft_m = get_peft_model(base, lora_cfg)
        turbo = ZeroForgettingTurboLM(peft_m, core_start=args.core_start, core_end=args.core_end, preserve_manifold_norm=True).to(device)
        params = [p_ for p_ in turbo.parameters() if p_.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.max_steps, eta_min=3e-5)
        rng = random.Random(sd * 100 + 7)
        t0 = time.perf_counter()
        print(f"\n=== [Part A] Training robust_turbo_warp2 (seed={sd}, steps={args.max_steps}, eos_w={args.eos_weight}, fill={args.fill_prob}) ===", flush=True)

        stage1_end = args.max_steps // 4
        last_loss = 0.0
        for step in range(1, args.max_steps + 1):
            turbo.train()
            if step <= stage1_end:
                depths, fill_p = [1, 2, 3], 0.0
            else:
                depths, fill_p = [1, 2, 3, 4], args.fill_prob
            exs, tmpls = sample_robust_batch(rng, args.batch_size, depths, eval_hashes, fill_prob=fill_p)
            x, am, cm, ft, st = encode_multi_template_warp_batch(exs, names, name_tok_ids, tokenizer, tmpls, stride=2)
            x, am, cm, ft, st = x.to(device), am.to(device), cm.to(device), ft.to(device), st.to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = turbo(x, attention_mask=am, num_loops=3, return_all_steps=True)
                floss = weighted_ce(out["logits"][cm], ft, eos_id, args.eos_weight)
                sloss = sum(weighted_ce(out["all_logits"][t][cm], st[:, t - 1], eos_id, args.eos_weight) for t in range(1, 3)) / 2
                loss = 0.5 * floss + 0.5 * sloss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            last_loss = float(loss.item())
            if step % 250 == 0 or step == args.max_steps:
                print(f"  [s={sd}] step {step:4d}/{args.max_steps} D={depths} fill={fill_p:.2f} loss={last_loss:.4f} (fl={floss.item():.4f} sl={sloss.item():.4f}) ({time.perf_counter()-t0:.1f}s)", flush=True)

        train_s = round(time.perf_counter() - t0, 1)
        turbo.eval()
        with torch.no_grad():
            post_t1 = turbo(probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], num_loops=1)["logits"]
            max_diff = float((ref_probe - post_t1).abs().max().item())
        ppl = compute_general_ppl(lambda x, am: turbo(x, attention_mask=am, num_loops=1)["logits"], tokenizer, GENERAL_JA_TEXTS, device)

        if sd == 42:
            ckpt_path = out_dir / "robust_turbo_warp2_s42.pt"
            t_keys = {n for n, p_ in turbo.named_parameters() if p_.requires_grad}
            torch.save({k: v.detach().cpu() for k, v in turbo.state_dict().items() if k in t_keys}, ckpt_path)
            print(f"  Saved seed=42 adapter checkpoint to {ckpt_path}", flush=True)

        turbo.enable_fast_inference()

        # Standard template D=1..20
        std_res = {}
        for bn in bucket_names:
            std_res[bn] = eval_template_split(turbo, buckets[bn], names, name_tok_ids, tokenizer, STANDARD_TEMPLATE, device, is_auto=False)
        std_str = " | ".join(f"{k}:{v['accuracy']:.3f}(e={v['errors']['early_eos']})" for k, v in std_res.items())
        print(f"--> [s={sd}] PPL={ppl:.4f} ({ppl-base_ppl:+.4f}, diff={max_diff:.6f}) | {std_str}", flush=True)

        # 3 strictly UNSEEN paraphrase templates on ID and OOD
        para_res = {}
        for tmpl in UNSEEN_PTR_TEMPLATES:
            p_id = eval_template_split(turbo, buckets["id_1_4"], names, name_tok_ids, tokenizer, tmpl, device, is_auto=False)
            p_ood = eval_template_split(turbo, buckets["ood_5_8"], names, name_tok_ids, tokenizer, tmpl, device, is_auto=False)
            para_res[tmpl.name] = {"id_1_4": p_id, "ood_5_8": p_ood}
            print(f"    Unseen [{tmpl.name:10s}]: ID={p_id['accuracy']:.4f} | OOD={p_ood['accuracy']:.4f}", flush=True)

        summary["seeds"].append({
            "seed": sd,
            "general_ppl": ppl,
            "ppl_delta": round(ppl - base_ppl, 4),
            "post_train_t1_max_logit_diff": max_diff,
            "final_loss": round(last_loss, 5),
            "train_seconds": train_s,
            "standard": std_res,
            "paraphrase": para_res,
        })
        _save()

        # =====================================================================
        # Part B: Integrated AutoTurboLM Entry Router Check (seed=42)
        # =====================================================================
        if sd == 42:
            print("\n=== [Part B] Training 58K Pass-0 Entry Router (6 templates vs 58 General/Hard Negs) ===", flush=True)
            turbo.disable_fast_inference()
            auto_m = AutoTurboLM(turbo, router_bottleneck=64).to(device)
            r_pos_exs = generate_pointer_split(120, [1, 2, 3, 4], 8042, num_nodes=24, exclude_hashes=eval_hashes)
            neg_all = TRAIN_GENERAL_NORMAL + TRAIN_GENERAL_HARD_NEG + TRAIN_ROUTE_HARD_NEG + TRAIN_TEMPLATE_HARD_NEG

            auto_m.eval()
            h_list, y_list = [], []
            with torch.no_grad():
                for i_ex, ex in enumerate(r_pos_exs):
                    tmpl = TRAIN_PTR_TEMPLATES[i_ex % len(TRAIN_PTR_TEMPLATES)]
                    x = torch.tensor([build_templated_warp_prompt_ids(ex, names, name_tok_ids, tokenizer, tmpl)], dtype=torch.long, device=device)
                    h0_q, *_ = auto_m.extract_pass0_state(x, None)
                    h_list.append(h0_q.float().cpu())
                    y_list.append(1.0)
                for txt in neg_all:
                    enc = tokenizer(txt, return_tensors="pt").to(device)
                    h0_q, *_ = auto_m.extract_pass0_state(enc["input_ids"], enc["attention_mask"])
                    h_list.append(h0_q.float().cpu())
                    y_list.append(0.0)

            H_tr = torch.cat(h_list, dim=0).to(device)
            Y_tr = torch.tensor(y_list, dtype=torch.float32, device=device)
            r_opt = torch.optim.AdamW(auto_m.entry_router.parameters(), lr=2e-3, weight_decay=0.05)
            for _ in range(200):
                auto_m.entry_router.train()
                r_opt.zero_grad(set_to_none=True)
                r_loss = F.binary_cross_entropy_with_logits(auto_m.entry_router(H_tr), Y_tr)
                r_loss.backward()
                r_opt.step()
            auto_m.eval()
            with torch.no_grad():
                tr_acc = ((torch.sigmoid(auto_m.entry_router(H_tr)) >= 0.5).float() == Y_tr).float().mean().item()
            print(f"  [Router] loss={r_loss.item():.5f} train_acc={tr_acc:.4f} (pos=120, neg={len(neg_all)})", flush=True)

            # PPL routed autonomously
            ppl_fp = 0
            def _auto_ppl(x, am):
                nonlocal ppl_fp
                res = auto_m.infer_single(x, am, max_loops=3, router_thresh=0.5, halting_mode="latent_gate", min_turbo_loops=3, halt_thresh=1.1)
                ppl_fp += int(res["turbo_activated"])
                return res["logits"]
            auto_ppl = compute_general_ppl(_auto_ppl, tokenizer, GENERAL_JA_TEXTS, device)

            # Enable Fast Merged-Core KV-cache for end-to-end eval
            turbo.enable_fast_inference()

            gen_groups = [
                ("normal", EVAL_GENERAL_NORMAL),
                ("ptr_hard", EVAL_GENERAL_HARD_NEG),
                ("route_hard", EVAL_ROUTE_HARD_NEG),
                ("template_hard", EVAL_TEMPLATE_HARD_NEG),
            ]
            gen_stats = {}
            tot_fp = 0
            for gn, texts in gen_groups:
                fp = 0
                for txt in texts:
                    enc = tokenizer(txt, return_tensors="pt").to(device)
                    res = auto_m.generate_auto_warp(enc["input_ids"], eos_id, num_loops=3, max_new_tokens_on=24, max_new_tokens_off=1, use_cache=True)
                    fp += int(res["turbo_activated"])
                tot_fp += fp
                gen_stats[gn] = {"fp": fp, "n": len(texts)}
                print(f"  Auto General {gn:14s}: FP={fp}/{len(texts)}", flush=True)

            auto_std = {}
            for bn in bucket_names:
                auto_std[bn] = eval_template_split(auto_m, buckets[bn], names, name_tok_ids, tokenizer, STANDARD_TEMPLATE, device, is_auto=True)
            auto_para = {}
            for tmpl in UNSEEN_PTR_TEMPLATES:
                ap_id = eval_template_split(auto_m, buckets["id_1_4"], names, name_tok_ids, tokenizer, tmpl, device, is_auto=True)
                ap_ood = eval_template_split(auto_m, buckets["ood_5_8"], names, name_tok_ids, tokenizer, tmpl, device, is_auto=True)
                auto_para[tmpl.name] = {"id_1_4": ap_id, "ood_5_8": ap_ood}
                print(f"  Auto Unseen [{tmpl.name:10s}]: recall(ID={100*ap_id['recall']:.1f}%, OOD={100*ap_ood['recall']:.1f}%) | acc(ID={ap_id['accuracy']:.4f}, OOD={ap_ood['accuracy']:.4f})", flush=True)

            summary["part_b_auto_router"] = {
                "general_36_fp": tot_fp,
                "general_groups": gen_stats,
                "auto_ppl": auto_ppl,
                "auto_ppl_delta": round(auto_ppl - base_ppl, 4),
                "auto_ppl_fp": ppl_fp,
                "standard": auto_std,
                "paraphrase": auto_para,
            }
            print(f"--> Part B Auto: Gen FP={tot_fp}/36 | PPL={auto_ppl:.4f} ({auto_ppl-base_ppl:+.4f}, fp={ppl_fp}/8)", flush=True)
            del auto_m
            _save()

        turbo.disable_fast_inference()
        del turbo, peft_m, base
        torch.cuda.empty_cache()

    # Aggregate 3-seed mean ± std
    for bn in bucket_names:
        accs = [s["standard"][bn]["accuracy"] for s in summary["seeds"]]
        eeos = [s["standard"][bn]["errors"]["early_eos"] for s in summary["seeds"]]
        offs = [s["standard"][bn]["errors"]["off_chain_hop"] for s in summary["seeds"]]
        lats = [s["standard"][bn]["lat_ms"] for s in summary["seeds"]]
        summary["agg_standard"][bn] = {
            "acc_mean": round(statistics.mean(accs), 4),
            "acc_std": round(statistics.pstdev(accs), 4),
            "early_eos_mean": round(statistics.mean(eeos), 2),
            "off_chain_mean": round(statistics.mean(offs), 2),
            "lat_ms_mean": round(statistics.mean(lats), 2),
        }
    for tmpl in UNSEEN_PTR_TEMPLATES:
        id_accs = [s["paraphrase"][tmpl.name]["id_1_4"]["accuracy"] for s in summary["seeds"]]
        ood_accs = [s["paraphrase"][tmpl.name]["ood_5_8"]["accuracy"] for s in summary["seeds"]]
        summary["agg_paraphrase"][tmpl.name] = {
            "id_acc_mean": round(statistics.mean(id_accs), 4),
            "id_acc_std": round(statistics.pstdev(id_accs), 4),
            "ood_acc_mean": round(statistics.mean(ood_accs), 4),
            "ood_acc_std": round(statistics.pstdev(ood_accs), 4),
        }
    _save()

    print("\n================ MILESTONE 8 (3-SEED MEAN ± STD) ================", flush=True)
    for bn, a in summary["agg_standard"].items():
        print(f"  STD {bn:10s}: {100*a['acc_mean']:5.1f} ± {100*a['acc_std']:4.1f}% | early_eos={a['early_eos_mean']:.1f} | off_chain={a['off_chain_mean']:.1f} | lat={a['lat_ms_mean']:.1f} ms", flush=True)
    for tname, a in summary["agg_paraphrase"].items():
        print(f"  UNSEEN {tname:10s}: ID {100*a['id_acc_mean']:5.1f} ± {100*a['id_acc_std']:4.1f}% | OOD {100*a['ood_acc_mean']:5.1f} ± {100*a['ood_acc_std']:4.1f}%", flush=True)
    print(f"Saved Milestone 8 summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
