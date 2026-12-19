"""Milestone 5: KV-Cached Auto-Warp SLM (Full Integration of M2 + M3 + M4).

Integrates:
- M2: ZeroForgettingTurboLM (exact bitwise 0.000000 T=1 bypass + Manifold-Scale Blending)
- M3: Pass-0 TurboEntryRouter (58K params, trained with hard negatives -> 0% FP)
- M4: turbo_warp2 (Stride K=2, num_loops=3 Latent-Warp CoT)
- NEW: Exact per-loop DynamicCache KV-caching (`generate_warp` & `generate_auto_warp`)

Benchmarks exactness (KV-cache vs uncached traces on all 120 OOD + 120 EXT queries),
general Japanese forgetting/FP (30 unseen prompts including 6 new 経路 hard negatives),
unseen paraphrase recall/accuracy, and single-query + 50/50 mixed workload latency.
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
from looped_slm.tasks.pointer_chasing import (
    _sample_pointer_example,
    generate_pointer_split,
    verify_disjoint_pointer_splits,
)
from looped_slm.trainer import set_seed
from looped_slm.turbo import ZeroForgettingTurboLM
from run_m2_turbo_vs_cot import GENERAL_JA_TEXTS, compute_general_ppl, select_entity_names
from run_m3_auto_turbo_ja import (
    EVAL_GENERAL_HARD_NEG,
    EVAL_GENERAL_NORMAL,
    TRAIN_GENERAL_HARD_NEG,
    TRAIN_GENERAL_NORMAL,
)
from run_m4_hybrid_warp_ja import (
    build_warp_prompt_ids,
    curriculum_depths,
    encode_warp_batch,
    parse_warp_sink_token,
    sample_online_batch,
)

# Extra 経路-flavored Japanese hard negatives strictly disjoint between train and eval
TRAIN_ROUTE_HARD_NEG = [
    "台風が日本列島を通過する経路の予測にはどのようなデータが使われますか？",
    "東京から大阪へ新幹線で行く最短の経路と所要時間を教えてください。",
    "血液が心臓から全身へ循環する経路をわかりやすく説明してください。",
    "貿易船がアジアからヨーロッパへ進む海上経路の歴史を教えてください。",
    "登山道の安全な経路を選ぶために事前に確認すべきことは何ですか？",
    "ネットワーク上でパケットが目的地に届く経路はどのように決まりますか？",
    "鳥が秋に南へ渡る際の移動経路について簡単に説明してください。",
    "避難経路を職場や学校であらかじめ確認しておく理由は何ですか？",
    "光がレンズを通って網膜に届く経路を小学生にもわかるように説明してください。",
    "京都から奈良へ観光で回るおすすめのバス経路を教えてください。",
]

EVAL_ROUTE_HARD_NEG = [
    "国際線の飛行機が日本からヨーロッパへ向かう経路が季節で変わる理由は？",
    "神経信号が脳から指先まで伝わる経路を簡潔に教えてください。",
    "台風情報で示される予想経路の円は何を表していますか？",
    "京都の主要観光地を半日で効率よく回る徒歩経路を提案してください。",
    "メールが送信者から受信者に届くまでの経路を簡単に説明してください。",
    "春と秋で渡り鳥の移動経路が変わることがあるのはなぜですか？",
]


def build_paraphrase_warp_prompt_ids(ex, names: list[str], name_tok_ids: list[int], tokenizer) -> list[int]:
    """Unseen paraphrase template (never seen during router or turbo training)."""
    rules = "、".join(f"{names[u]}の次は{names[v]}" for u, v in ex.edges)
    prefix_ids = tokenizer.encode(f"条件：{rules}。道のり：", add_special_tokens=True)
    return prefix_ids + [name_tok_ids[ex.src]]


def train_turbo_warp2_fallback(turbo: ZeroForgettingTurboLM, names, name_tok_ids, tokenizer, eval_hashes, args, device):
    """Fallback training if M4 checkpoint is missing."""
    print(f"M4 checkpoint not found; training turbo_warp2 for {args.max_steps} steps...", flush=True)
    params = [p for p in turbo.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    rng = random.Random(args.seed * 100 + 7)
    t0 = time.perf_counter()
    for step in range(1, args.max_steps + 1):
        turbo.train()
        depths = curriculum_depths(step, args.max_steps)
        exs = sample_online_batch(rng, 16, depths, eval_hashes)
        x, am, ckpt_mask, final_tgts, shape_tgts = encode_warp_batch(exs, names, name_tok_ids, tokenizer, stride=2)
        x, am, ckpt_mask = x.to(device), am.to(device), ckpt_mask.to(device)
        final_tgts, shape_tgts = final_tgts.to(device), shape_tgts.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = turbo(x, attention_mask=am, num_loops=3, return_all_steps=True)
            floss = F.cross_entropy(out["logits"][ckpt_mask], final_tgts)
            sloss = sum(F.cross_entropy(out["all_logits"][t][ckpt_mask], shape_tgts[:, t - 1]) for t in range(1, 3)) / 2
            loss = 0.5 * floss + 0.5 * sloss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 200 == 0:
            print(f"[Fallback turbo_warp2] step {step}/{args.max_steps} loss={loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Milestone 5: KV-Cached Auto-Warp SLM (M2+M3+M4 Integration)")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--core-start", type=int, default=8)
    p.add_argument("--core-end", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--n-eval", type=int, default=120)
    p.add_argument("--n-latency", type=int, default=40)
    p.add_argument("--router-thresh", type=float, default=0.5)
    p.add_argument("--m4-ckpt", type=str, default="runs/m4_hybrid_warp_qwen05b_ja/seed_42/turbo_warp2_adapters.pt")
    p.add_argument("--m4-summary", type=str, default="runs/m4_hybrid_warp_qwen05b_ja/seed_42/summary.json")
    p.add_argument("--out-dir", type=str, default="runs/m5_auto_warp_kv_qwen05b_ja")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model_id} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    eos_id = tokenizer.eos_token_id

    names, name_tok_ids = select_entity_names(tokenizer, "ja", k=16)
    print(f"Selected 16 single-token JA names: {names}", flush=True)

    # Exact same M4 disjoint splits + disjoint paraphrase split
    val_id = generate_pointer_split(args.n_eval, [1, 2, 3, 4], args.seed * 10 + 11, num_nodes=16)
    h1 = {e.canonical_hash for e in val_id}
    ood_5_8 = generate_pointer_split(args.n_eval, [5, 6, 7, 8], args.seed * 10 + 12, num_nodes=16, exclude_hashes=h1)
    h2 = h1 | {e.canonical_hash for e in ood_5_8}
    ext_9_12 = generate_pointer_split(args.n_eval, [9, 10, 11, 12], args.seed * 10 + 13, num_nodes=16, exclude_hashes=h2)
    h3 = h2 | {e.canonical_hash for e in ext_9_12}
    para_ex = generate_pointer_split(30, [1, 2, 3, 4], args.seed * 10 + 14, num_nodes=16, exclude_hashes=h3)
    split_counts = verify_disjoint_pointer_splits(val_id=val_id, ood_5_8=ood_5_8, ext_9_12=ext_9_12, para=para_ex)
    eval_hashes = h3 | {e.canonical_hash for e in para_ex}
    print(f"Disjoint splits verified: {split_counts}", flush=True)

    # Load unmodified base model & reference PPL + reference logits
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
    peft_model = get_peft_model(base, lora_cfg)
    turbo = ZeroForgettingTurboLM(peft_model, core_start=args.core_start, core_end=args.core_end, preserve_manifold_norm=True).to(device)
    auto_warp = AutoTurboLM(turbo, router_bottleneck=64).to(device)

    # Reference unmodified base logits & PPL (with adapters disabled)
    turbo.eval()
    base_ppl = compute_general_ppl(lambda x, am: turbo(x, attention_mask=am, num_loops=1)["logits"], tokenizer, GENERAL_JA_TEXTS, device)
    gen_eval_groups = [
        ("general_normal", EVAL_GENERAL_NORMAL),
        ("general_hard_neg", EVAL_GENERAL_HARD_NEG),
        ("general_route_hard_neg", EVAL_ROUTE_HARD_NEG),
    ]
    all_eval_gen = EVAL_GENERAL_NORMAL + EVAL_GENERAL_HARD_NEG + EVAL_ROUTE_HARD_NEG
    ref_gen_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for txt in all_eval_gen:
            enc = tokenizer(txt, return_tensors="pt").to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg = turbo(enc["input_ids"], attention_mask=enc["attention_mask"], num_loops=1)["logits"][:, -1, :].clone()
            ref_gen_logits.append(lg)
    print(f"Base General JA PPL: {base_ppl:.4f}", flush=True)

    # Stage 1: Load M4 turbo_warp2 adapter checkpoint (or fallback)
    ckpt_in = Path(args.m4_ckpt)
    if ckpt_in.exists():
        state = torch.load(ckpt_in, map_location=device, weights_only=True)
        missing, unexpected = turbo.load_state_dict(state, strict=False)
        print(f"Loaded M4 turbo_warp2 checkpoint from {ckpt_in} ({len(state)} tensors, unexpected={len(unexpected)})", flush=True)
    else:
        train_turbo_warp2_fallback(turbo, names, name_tok_ids, tokenizer, eval_hashes, args, device)

    # Stage 2: Train Pass-0 TurboEntryRouter (58,369 params) on frozen h_0
    router_params_n = sum(p_.numel() for p_ in auto_warp.entry_router.parameters())
    print(f"\n=== Training Pass-0 Entry Router ({router_params_n:,} params) ===", flush=True)
    router_pos_exs = generate_pointer_split(120, [1, 2, 3, 4], args.seed * 10 + 21, num_nodes=16, exclude_hashes=eval_hashes)
    neg_prompts = TRAIN_GENERAL_NORMAL + TRAIN_GENERAL_HARD_NEG + TRAIN_ROUTE_HARD_NEG
    print(f"Router train set: {len(router_pos_exs)} Warp positives | {len(neg_prompts)} negatives (20 normal + 20 hard + 10 経路 hard)", flush=True)

    auto_warp.eval()
    h_list, y_list = [], []
    with torch.no_grad():
        for ex in router_pos_exs:
            p_ids = build_warp_prompt_ids(ex, names, name_tok_ids, tokenizer)
            x = torch.tensor([p_ids], dtype=torch.long, device=device)
            h0_q, *_ = auto_warp.extract_pass0_state(x, None)
            h_list.append(h0_q.float().cpu())
            y_list.append(1.0)
        for txt in neg_prompts:
            enc = tokenizer(txt, return_tensors="pt").to(device)
            h0_q, *_ = auto_warp.extract_pass0_state(enc["input_ids"], enc["attention_mask"])
            h_list.append(h0_q.float().cpu())
            y_list.append(0.0)

    H_train = torch.cat(h_list, dim=0).to(device)
    Y_train = torch.tensor(y_list, dtype=torch.float32, device=device)
    r_opt = torch.optim.AdamW(auto_warp.entry_router.parameters(), lr=2e-3, weight_decay=0.05)
    for _ in range(200):
        auto_warp.entry_router.train()
        r_opt.zero_grad(set_to_none=True)
        r_loss = F.binary_cross_entropy_with_logits(auto_warp.entry_router(H_train), Y_train)
        r_loss.backward()
        r_opt.step()
    auto_warp.eval()
    with torch.no_grad():
        tr_acc = ((torch.sigmoid(auto_warp.entry_router(H_train)) >= args.router_thresh).float() == Y_train).float().mean().item()
    print(f"[EntryRouter] 200 epochs done: loss={r_loss.item():.5f} train_acc={tr_acc:.4f}", flush=True)

    out_dir = Path(args.out_dir) / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_state = {
        k: v.detach().cpu()
        for k, v in auto_warp.state_dict().items()
        if ("lora_" in k or "turbo_adapter" in k or "entry_router" in k)
    }
    ckpt_out = out_dir / "auto_warp2_adapters.pt"
    torch.save(save_state, ckpt_out)
    print(f"Saved integrated Auto-Warp checkpoint to {ckpt_out} ({len(save_state)} tensors)", flush=True)

    # Warmup GPU
    for txt in EVAL_GENERAL_NORMAL[:3]:
        enc = tokenizer(txt, return_tensors="pt").to(device)
        _ = auto_warp.generate_auto_warp(enc["input_ids"], eos_id, num_loops=3, max_new_tokens_on=16, max_new_tokens_off=1, use_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    summary: dict = {
        "args": vars(args),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "split_counts": split_counts,
        "router_params": router_params_n,
        "base_general_ppl": base_ppl,
        "general_eval": {},
        "paraphrase_eval": {},
        "exactness": {},
        "reasoning": {},
        "mixed_50_50": {},
    }

    # =========================================================================
    # Eval 1: General Japanese (30 unseen prompts: 12 normal + 12 hard + 6 経路 hard)
    # =========================================================================
    print("\n=== Eval 1: General Japanese (Zero-Forgetting & Hard-Negative FP) ===", flush=True)
    idx_offset = 0
    total_fp = 0
    max_gen_diff = 0.0
    gen_lat_auto: list[float] = []
    for gname, texts in gen_eval_groups:
        fp = 0
        lats = []
        p_turbos = []
        g_diff = 0.0
        for txt in texts:
            enc = tokenizer(txt, return_tensors="pt").to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = auto_warp.generate_auto_warp(
                enc["input_ids"], eos_id, num_loops=3, max_new_tokens_on=16, max_new_tokens_off=1,
                router_thresh=args.router_thresh, use_cache=True,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            lats.append(dt)
            fp += int(res["turbo_activated"])
            p_turbos.append(round(res["p_turbo"], 5))
            diff = float((ref_gen_logits[idx_offset] - res["first_logits"]).abs().max().item())
            g_diff = max(g_diff, diff)
            max_gen_diff = max(max_gen_diff, diff)
            if idx_offset < 24:  # first 12 normal + 12 hard neg for 50/50 mixed benchmark
                gen_lat_auto.append(dt)
            idx_offset += 1
        total_fp += fp
        summary["general_eval"][gname] = {
            "n": len(texts),
            "fp": fp,
            "fp_rate": round(fp / len(texts), 4),
            "max_logit_diff": g_diff,
            "mean_lat_ms": round(sum(lats) / len(lats), 2),
            "p_turbo": p_turbos,
        }
        print(f"  {gname:24s}: FP={fp}/{len(texts)} | max_logit_diff={g_diff:.6f} | mean_lat={sum(lats)/len(lats):.2f} ms", flush=True)

    # General JA PPL routed autonomously
    ppl_fp = 0
    def _auto_ppl_fn(x, am):
        nonlocal ppl_fp
        res = auto_warp.infer_single(x, am, max_loops=3, router_thresh=args.router_thresh, halting_mode="latent_gate", min_turbo_loops=3, halt_thresh=1.1)
        ppl_fp += int(res["turbo_activated"])
        return res["logits"]
    auto_ppl = compute_general_ppl(_auto_ppl_fn, tokenizer, GENERAL_JA_TEXTS, device)
    summary["general_eval"]["ppl"] = {
        "base": base_ppl,
        "auto_warp": auto_ppl,
        "delta": round(auto_ppl - base_ppl, 4),
        "fp": ppl_fp,
        "n": len(GENERAL_JA_TEXTS),
        "total_30_fp": total_fp,
        "total_30_max_logit_diff": max_gen_diff,
    }
    print(f"  General JA PPL          : {auto_ppl:.4f} (delta={auto_ppl-base_ppl:+.4f}, FP={ppl_fp}/{len(GENERAL_JA_TEXTS)}) | 30-prompt FP={total_fp}/30, max_diff={max_gen_diff:.6f}", flush=True)

    # =========================================================================
    # Eval 2: Unseen Paraphrase Warp (N=30, D=1..4)
    # =========================================================================
    print("\n=== Eval 2: Unseen Paraphrase Warp (条件：...。道のり：) ===", flush=True)
    p_recall = p_cor = 0
    p_lats = []
    p_toks = []
    p_probs = []
    for ex in para_ex:
        p_ids = build_paraphrase_warp_prompt_ids(ex, names, name_tok_ids, tokenizer)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = auto_warp.generate_auto_warp(
            x, eos_id, num_loops=3, max_new_tokens_on=16, max_new_tokens_off=1,
            router_thresh=args.router_thresh, use_cache=True,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        p_lats.append((time.perf_counter() - t0) * 1000.0)
        p_recall += int(res["turbo_activated"])
        pred = parse_warp_sink_token(res["generated_ids"], eos_id)
        p_cor += int(pred == name_tok_ids[ex.sink])
        p_toks.append(res["n_tokens"])
        p_probs.append(round(res["p_turbo"], 4))
    summary["paraphrase_eval"] = {
        "n": len(para_ex),
        "recall": p_recall,
        "recall_rate": round(p_recall / len(para_ex), 4),
        "accuracy": round(p_cor / len(para_ex), 4),
        "mean_tokens": round(sum(p_toks) / len(p_toks), 2),
        "mean_lat_ms": round(sum(p_lats) / len(p_lats), 2),
        "p_turbo_min": min(p_probs),
    }
    print(f"  Paraphrase: recall={p_recall}/{len(para_ex)} ({100*p_recall/len(para_ex):.1f}%) | acc={p_cor/len(para_ex):.4f} | toks={sum(p_toks)/len(p_toks):.2f} | lat={sum(p_lats)/len(p_lats):.2f} ms", flush=True)

    # =========================================================================
    # Eval 3: Exactness (KV-cache vs Uncached) & Latency on ID / OOD / EXT
    # =========================================================================
    print("\n=== Eval 3: Exactness & Latency (ID / OOD / EXT) ===", flush=True)
    def eval_split(split_name: str, exs):
        # Warmup
        for ex in exs[:3]:
            x = torch.tensor([build_warp_prompt_ids(ex, names, name_tok_ids, tokenizer)], dtype=torch.long, device=device)
            _ = turbo.generate_warp(x, eos_id, num_loops=3, max_new_tokens=16, use_cache=True)
            _ = auto_warp.generate_auto_warp(x, eos_id, num_loops=3, max_new_tokens_on=16, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize()

        cor_kv = cor_nc = cor_auto = exact_match = recall_auto = 0
        toks_kv, toks_auto = [], []
        lat_nc, lat_kv, lat_auto = [], [], []
        by_d_kv: dict[int, int] = {}
        by_d_tot: dict[int, int] = {}
        mismatches = []

        for i, ex in enumerate(exs):
            x = torch.tensor([build_warp_prompt_ids(ex, names, name_tok_ids, tokenizer)], dtype=torch.long, device=device)
            sink_id = name_tok_ids[ex.sink]
            measure = i < args.n_latency

            # Uncached turbo_warp2
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen_nc, n_nc = turbo.generate_warp(x, eos_id, num_loops=3, max_new_tokens=16, use_cache=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if measure:
                lat_nc.append((time.perf_counter() - t0) * 1000.0)

            # KV-cached turbo_warp2
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen_kv, n_kv = turbo.generate_warp(x, eos_id, num_loops=3, max_new_tokens=16, use_cache=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if measure:
                lat_kv.append((time.perf_counter() - t0) * 1000.0)

            # KV-cached auto_warp2
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res_auto = auto_warp.generate_auto_warp(
                x, eos_id, num_loops=3, max_new_tokens_on=16, max_new_tokens_off=1,
                router_thresh=args.router_thresh, use_cache=True,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            if measure:
                lat_auto.append((time.perf_counter() - t0) * 1000.0)

            ok_nc = int(parse_warp_sink_token(gen_nc, eos_id) == sink_id)
            ok_kv = int(parse_warp_sink_token(gen_kv, eos_id) == sink_id)
            ok_auto = int(parse_warp_sink_token(res_auto["generated_ids"], eos_id) == sink_id)
            cor_nc += ok_nc
            cor_kv += ok_kv
            cor_auto += ok_auto
            recall_auto += int(res_auto["turbo_activated"])
            if gen_kv == gen_nc:
                exact_match += 1
            elif len(mismatches) < 5:
                mismatches.append({"depth": ex.depth, "gen_nc": gen_nc, "gen_kv": gen_kv, "ok_nc": ok_nc, "ok_kv": ok_kv})
            toks_kv.append(n_kv)
            toks_auto.append(res_auto["n_tokens"])
            by_d_tot[ex.depth] = by_d_tot.get(ex.depth, 0) + 1
            by_d_kv[ex.depth] = by_d_kv.get(ex.depth, 0) + ok_kv

        n = len(exs)
        res = {
            "n": n,
            "acc_uncached": round(cor_nc / n, 4),
            "acc_kv": round(cor_kv / n, 4),
            "acc_auto_kv": round(cor_auto / n, 4),
            "auto_recall": round(recall_auto / n, 4),
            "exact_trace_match": f"{exact_match}/{n}",
            "exact_trace_match_rate": round(exact_match / n, 4),
            "mean_tokens_kv": round(sum(toks_kv) / n, 2),
            "mean_tokens_auto": round(sum(toks_auto) / n, 2),
            "by_depth_kv": {str(d): round(by_d_kv[d] / by_d_tot[d], 4) for d in sorted(by_d_tot)},
            "lat_ms_uncached": round(sum(lat_nc) / len(lat_nc), 2),
            "lat_ms_kv": round(sum(lat_kv) / len(lat_kv), 2),
            "lat_ms_auto_kv": round(sum(lat_auto) / len(lat_auto), 2),
            "speedup_kv_vs_uncached": round((sum(lat_nc) / len(lat_nc)) / max(1e-6, sum(lat_kv) / len(lat_kv)), 2),
            "mismatches": mismatches,
        }
        print(
            f"  {split_name:8s}: acc(nc={res['acc_uncached']:.4f}, kv={res['acc_kv']:.4f}, auto={res['acc_auto_kv']:.4f}) "
            f"| exact={res['exact_trace_match']} ({100*res['exact_trace_match_rate']:.1f}%) "
            f"| recall={100*res['auto_recall']:.1f}% | lat(nc={res['lat_ms_uncached']:.1f} -> kv={res['lat_ms_kv']:.1f} -> auto={res['lat_ms_auto_kv']:.1f} ms, {res['speedup_kv_vs_uncached']:.2f}x)",
            flush=True,
        )
        return res, lat_nc, lat_kv, lat_auto

    r_id, _, _, _ = eval_split("val_id", val_id)
    r_ood, nc_ood, kv_ood, auto_ood = eval_split("ood_5_8", ood_5_8)
    r_ext, nc_ext, kv_ext, auto_ext = eval_split("ext_9_12", ext_9_12)
    summary["reasoning"] = {"val_id": r_id, "ood_5_8": r_ood, "ext_9_12": r_ext}
    summary["exactness"] = {
        "ood_match": r_ood["exact_trace_match"],
        "ext_match": r_ext["exact_trace_match"],
    }

    # =========================================================================
    # Eval 4: 50/50 Mixed Workload (24 General JA + 24 Reasoning [12 OOD + 12 EXT])
    # =========================================================================
    print("\n=== Eval 4: 50/50 Mixed Workload Latency (24 General JA + 24 Reasoning) ===", flush=True)
    # Measure always-on turbo_warp2 (KV & uncached) on the same 24 General JA prompts (1st-token)
    gen_lat_always_kv, gen_lat_always_nc = [], []
    for txt in (EVAL_GENERAL_NORMAL + EVAL_GENERAL_HARD_NEG):
        enc = tokenizer(txt, return_tensors="pt").to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = turbo.generate_warp(enc["input_ids"], eos_id, num_loops=3, max_new_tokens=1, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        gen_lat_always_kv.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = turbo.generate_warp(enc["input_ids"], eos_id, num_loops=3, max_new_tokens=1, use_cache=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        gen_lat_always_nc.append((time.perf_counter() - t0) * 1000.0)

    reas_auto = auto_ood[:12] + auto_ext[:12]
    reas_kv = kv_ood[:12] + kv_ext[:12]
    reas_nc = nc_ood[:12] + nc_ext[:12]

    mix_auto = sum(gen_lat_auto + reas_auto) / 48.0
    mix_kv = sum(gen_lat_always_kv + reas_kv) / 48.0
    mix_nc = sum(gen_lat_always_nc + reas_nc) / 48.0

    m4_cot_ref = {}
    m4_sum_path = Path(args.m4_summary)
    if m4_sum_path.exists():
        m4_data = json.loads(m4_sum_path.read_text(encoding="utf-8"))
        cot = m4_data["models"].get("full_cot_lora", {})
        if cot:
            m4_cot_ref = {
                "ood_ms": cot["latency"]["ood"]["ms_per_query"],
                "ext_ms": cot["latency"]["ext"]["ms_per_query"],
                "ood_acc": cot["eval_ood"]["accuracy"],
                "ext_acc": cot["eval_ext"]["accuracy"],
                "ood_toks": cot["eval_ood"]["mean_gen_tokens"],
                "ext_toks": cot["eval_ext"]["mean_gen_tokens"],
                "ppl": cot["general_ppl"],
                "ppl_delta": cot["general_ppl_delta"],
                "speedup_auto_kv_vs_cot_ood": round(cot["latency"]["ood"]["ms_per_query"] / max(1e-6, r_ood["lat_ms_auto_kv"]), 2),
                "speedup_auto_kv_vs_cot_ext": round(cot["latency"]["ext"]["ms_per_query"] / max(1e-6, r_ext["lat_ms_auto_kv"]), 2),
            }

    summary["mixed_50_50"] = {
        "n_general": 24,
        "n_reasoning": 24,
        "general_auto_ms": round(sum(gen_lat_auto) / 24.0, 2),
        "general_always_kv_ms": round(sum(gen_lat_always_kv) / 24.0, 2),
        "general_always_nc_ms": round(sum(gen_lat_always_nc) / 24.0, 2),
        "mixed_auto_warp_kv_ms": round(mix_auto, 2),
        "mixed_always_warp_kv_ms": round(mix_kv, 2),
        "mixed_always_warp_nc_ms": round(mix_nc, 2),
        "speedup_auto_kv_vs_always_kv": round(mix_kv / max(1e-6, mix_auto), 2),
        "speedup_auto_kv_vs_always_nc": round(mix_nc / max(1e-6, mix_auto), 2),
        "m4_full_cot_ref": m4_cot_ref,
    }
    print(f"  Mixed 50/50 (PEFT): always_nc={mix_nc:.1f} ms -> always_kv={mix_kv:.1f} ms -> auto_kv={mix_auto:.1f} ms ({mix_nc/mix_auto:.2f}x total, {mix_kv/mix_auto:.2f}x vs always_kv)", flush=True)

    # =========================================================================
    # Eval 5: Fast Merged-Core Inference (Eliminating PEFT wrapper & toggle overhead!)
    # =========================================================================
    print("\n=== Eval 5: Fast Merged-Core KV-Cached Auto-Warp ===", flush=True)
    turbo.enable_fast_inference()
    # Warmup fast path
    for txt in EVAL_GENERAL_NORMAL[:3]:
        enc = tokenizer(txt, return_tensors="pt").to(device)
        _ = auto_warp.generate_auto_warp(enc["input_ids"], eos_id, num_loops=3, max_new_tokens_on=16, max_new_tokens_off=1, use_cache=True)
    for ex in ood_5_8[:3]:
        x = torch.tensor([build_warp_prompt_ids(ex, names, name_tok_ids, tokenizer)], dtype=torch.long, device=device)
        _ = auto_warp.generate_auto_warp(x, eos_id, num_loops=3, max_new_tokens_on=16, max_new_tokens_off=1, use_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Check General JA 30 prompts FP & latency under fast path
    fast_gen_fp = 0
    fast_gen_lats = []
    fast_gen_max_diff = 0.0
    for i_g, txt in enumerate(all_eval_gen):
        enc = tokenizer(txt, return_tensors="pt").to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res_f = auto_warp.generate_auto_warp(
            enc["input_ids"], eos_id, num_loops=3, max_new_tokens_on=16, max_new_tokens_off=1,
            router_thresh=args.router_thresh, use_cache=True,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        fast_gen_fp += int(res_f["turbo_activated"])
        if i_g < 24:
            fast_gen_lats.append(dt)
        fast_gen_max_diff = max(fast_gen_max_diff, float((ref_gen_logits[i_g] - res_f["first_logits"]).abs().max().item()))

    fast_split_stats = {}
    fast_reas_lats = []
    for sname, exs in [("val_id", val_id), ("ood_5_8", ood_5_8), ("ext_9_12", ext_9_12)]:
        cor_f = rec_f = 0
        toks_f, lats_f = [], []
        for i, ex in enumerate(exs):
            x = torch.tensor([build_warp_prompt_ids(ex, names, name_tok_ids, tokenizer)], dtype=torch.long, device=device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res_f = auto_warp.generate_auto_warp(
                x, eos_id, num_loops=3, max_new_tokens_on=16, max_new_tokens_off=1,
                router_thresh=args.router_thresh, use_cache=True,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            if i < args.n_latency:
                lats_f.append(dt)
            if sname in ("ood_5_8", "ext_9_12") and i < 12:
                fast_reas_lats.append(dt)
            cor_f += int(parse_warp_sink_token(res_f["generated_ids"], eos_id) == name_tok_ids[ex.sink])
            rec_f += int(res_f["turbo_activated"])
            toks_f.append(res_f["n_tokens"])
        fast_split_stats[sname] = {
            "accuracy": round(cor_f / len(exs), 4),
            "recall": round(rec_f / len(exs), 4),
            "mean_tokens": round(sum(toks_f) / len(toks_f), 2),
            "lat_ms_fast_auto_kv": round(sum(lats_f) / len(lats_f), 2),
        }
        print(f"  fast {sname:8s}: acc={cor_f/len(exs):.4f} | recall={100*rec_f/len(exs):.1f}% | toks={sum(toks_f)/len(toks_f):.2f} | lat={sum(lats_f)/len(lats_f):.2f} ms", flush=True)

    fast_mix = sum(fast_gen_lats + fast_reas_lats) / 48.0
    fast_gen_mean = sum(fast_gen_lats) / 24.0
    summary["fast_merged_core"] = {
        "general_30_fp": fast_gen_fp,
        "general_30_max_diff": fast_gen_max_diff,
        "general_24_mean_ms": round(fast_gen_mean, 2),
        "splits": fast_split_stats,
        "mixed_50_50_ms": round(fast_mix, 2),
        "speedup_vs_peft_kv_ood": round(r_ood["lat_ms_auto_kv"] / max(1e-6, fast_split_stats["ood_5_8"]["lat_ms_fast_auto_kv"]), 2),
        "speedup_vs_peft_kv_ext": round(r_ext["lat_ms_auto_kv"] / max(1e-6, fast_split_stats["ext_9_12"]["lat_ms_fast_auto_kv"]), 2),
        "speedup_vs_peft_kv_mixed": round(mix_auto / max(1e-6, fast_mix), 2),
        "speedup_vs_m4_cot_ood": round(m4_cot_ref["ood_ms"] / max(1e-6, fast_split_stats["ood_5_8"]["lat_ms_fast_auto_kv"]), 2) if m4_cot_ref else None,
        "speedup_vs_m4_cot_ext": round(m4_cot_ref["ext_ms"] / max(1e-6, fast_split_stats["ext_9_12"]["lat_ms_fast_auto_kv"]), 2) if m4_cot_ref else None,
    }
    print(
        f"  FAST General 30 FP={fast_gen_fp}/30, max_diff={fast_gen_max_diff:.6f}, gen24_lat={fast_gen_mean:.2f} ms | "
        f"Mixed 50/50={fast_mix:.2f} ms ({mix_auto/fast_mix:.2f}x faster than PEFT KV!)",
        flush=True,
    )
    if m4_cot_ref:
        print(
            f"  FAST vs M4 full_cot_lora: OOD {summary['fast_merged_core']['speedup_vs_m4_cot_ood']:.2f}x "
            f"({fast_split_stats['ood_5_8']['lat_ms_fast_auto_kv']:.1f} vs {m4_cot_ref['ood_ms']:.1f} ms) | "
            f"EXT {summary['fast_merged_core']['speedup_vs_m4_cot_ext']:.2f}x "
            f"({fast_split_stats['ext_9_12']['lat_ms_fast_auto_kv']:.1f} vs {m4_cot_ref['ext_ms']:.1f} ms)",
            flush=True,
        )
    turbo.disable_fast_inference()

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Milestone 5 summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
