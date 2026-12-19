"""Milestone 6: Beyond Pointer Chasing — Japanese Multi-Step Arithmetic & Multi-Task Auto-Warp.

Part A (Pure New-Domain Showdown on Qwen/Qwen2.5-0.5B-Instruct):
  Compares on bounded (0..9) Japanese sequential arithmetic (ID D=2..5, OOD D=6..9, EXT D=10..13):
    1. arith_full_cot_lora
    2. arith_standard_warp2 (K=2, T=1, KV-cache)
    3. arith_turbo_warp2    (K=2, T=3, ZeroForgettingTurboLM + Fast Merged-Core KV-cache)
  Supports `--anchored` for controlled diagnosis of step-position drift (`次に...` vs `手順kで...`).

Part B (Unified Multi-Task Zero-Forgetting Auto-Warp):
  Trains ONE adapter + ONE 58K Pass-0 Entry Router to serve:
    - General Japanese (Normal + Pointer Hard Neg + Route Hard Neg + Arith Hard Neg -> 0% FP, +0.0000 PPL)
    - Japanese Pointer Chasing (ID D=1..4, OOD D=5..8, EXT D=9..12)
    - Japanese Sequential Arithmetic (ID D=2..5, OOD D=6..9, EXT D=10..13)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from looped_slm.auto_turbo import AutoTurboLM
from looped_slm.tasks.arithmetic_ja import (
    build_arith_warp_prompt_ids,
    build_stateful_arith_warp_prompt_ids,
    format_arith_cot_pair,
    format_stateful_arith_cot_pair,
    generate_arith_split,
    generate_stateful_arith_split,
    sample_arith_example,
    sample_stateful_arith_example,
    verify_disjoint_arith_splits,
    verify_disjoint_stateful_arith_splits,
)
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
    build_warp_checkpoints,
    build_warp_prompt_ids,
    curriculum_depths,
    encode_warp_batch,
    parse_warp_sink_token,
    sample_online_batch,
)
from run_m5_auto_warp_kv_ja import EVAL_ROUTE_HARD_NEG, TRAIN_ROUTE_HARD_NEG


# Arithmetic-flavored hard negatives (strictly disjoint between train and eval)
TRAIN_ARITH_HARD_NEG = [
    "最初は3個だけリンゴを買いましたが、次に2個食べると栄養バランスはどうなりますか？",
    "料理で最初は1さじの塩を入れ、次に味を見て調整するコツを教えてください。",
    "健康のために最初は2キロ歩いて、次に距離を伸ばしていく運動計画の考え方は？",
    "貯金は最初は4万円から始めて、次に少しずつ増やすための節約術を教えてください。",
    "勉強は最初は1日1時間にして、次に習慣化していく方法を説明してください。",
    "筋トレで最初は3セット行い、次に負荷を上げるタイミングで気をつけることは？",
    "園芸で最初は2日に1回水をやり、次に夏場に変えるべき管理方法を教えてください。",
    "手順1で下準備をして、手順2で炒める中華料理の一般的なコツは何ですか？",
    "最初は4人で始めたプロジェクトが、次に拡大したときに必要なマネジメントは？",
    "子どもが最初は1桁の計算から学び、次に繰り上がりを理解する教育のポイントは？",
    "最初は3ページだけ読書して、次に読む量を増やすメリットを教えてください。",
    "旅行の荷物は最初は2つのバッグに分け、次に整理するときの工夫は何ですか？",
    "睡眠時間は最初は1時間削るだけで集中力にどう影響しますか？",
    "計算手順を丁寧に書く習慣をつけることで数学のミスが減る理由を教えてください。",
    "手順1で材料を計り、手順2で混ぜるお菓子作りの基本を簡単に説明してください。",
]

EVAL_ARITH_HARD_NEG = [
    "最初は2個だった趣味の道具が、次に増えていったときの収納の工夫を教えてください。",
    "ランニングで最初は3分走り、次に歩くインターバル走のメリットは何ですか？",
    "最初は1人暮らしで自炊を始めるとき、次に揃えるべき調理器具を3つ挙げてください。",
    "手順1でお湯を沸かし、手順2で茶葉を蒸らす美味しい紅茶の入れ方は？",
    "最初は4時間眠って、次に昼寝で補う生活リズムは健康に良いですか？",
    "英単語を最初は1日2語ずつ覚えるだけでも続ける意味はありますか？",
    "最初は3度だった朝の気温が、次に上がるときの服装選びのポイントは？",
    "会議で最初は1つの論点に絞り、次に全体へ広げる進行のコツを教えてください。",
    "最初は2枚の紙から始める折り紙の基本的な楽しみ方を教えてください。",
    "手順1で野菜を切り、手順2で煮込むカレーの隠し味は何がおすすめですか？",
]


def select_digit_token_ids(tokenizer) -> list[int]:
    ids = []
    for d in range(10):
        toks = tokenizer.encode(str(d), add_special_tokens=False)
        assert len(toks) == 1, f"Digit {d} is not single token: {toks}"
        ids.append(toks[0])
    return ids


def encode_arith_warp_batch(examples, digit_tok_ids: list[int], tokenizer, stride: int = 2, anchored: bool = False):
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    seqs, ckpt_positions, flat_final, flat_shape = [], [], [], []

    for ex in examples:
        states = list(ex.states)
        ckpt_idx = build_warp_checkpoints(states, stride)
        prompt_ids = build_arith_warp_prompt_ids(ex, digit_tok_ids, tokenizer, anchored=anchored)
        target_node_ids = [digit_tok_ids[states[p]] for p in ckpt_idx[1:]]
        seq = prompt_ids + target_node_ids
        p_end = len(prompt_ids) - 1
        positions = [p_end + j for j in range(len(ckpt_idx))]

        seqs.append(seq)
        ckpt_positions.append(positions)

        for j, idx_pos in enumerate(ckpt_idx):
            if j < len(ckpt_idx) - 1:
                nxt_pos = ckpt_idx[j + 1]
                flat_final.append(digit_tok_ids[states[nxt_pos]])
                flat_shape.append([digit_tok_ids[states[min(idx_pos + t, nxt_pos)]] for t in range(1, stride + 1)])
            else:
                flat_final.append(eos_id)
                flat_shape.append([eos_id] * stride)

    bsz = len(seqs)
    ml = max(len(s) for s in seqs)
    input_ids = torch.full((bsz, ml), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, ml), dtype=torch.long)
    ckpt_mask = torch.zeros((bsz, ml), dtype=torch.bool)
    for i, (s, pl) in enumerate(zip(seqs, ckpt_positions)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, : len(s)] = 1
        for p in pl:
            ckpt_mask[i, p] = True

    return input_ids, attn_mask, ckpt_mask, torch.tensor(flat_final, dtype=torch.long), torch.tensor(flat_shape, dtype=torch.long)


def arith_curriculum(step: int, max_steps: int) -> list[int]:
    if step <= max_steps // 4:
        return [2, 3]
    if step <= max_steps // 2:
        return [2, 3, 4]
    return [2, 3, 4, 5]


def sample_arith_batch(rng: random.Random, batch_size: int, depths: list[int], eval_hashes: set[str]):
    exs = []
    while len(exs) < batch_size:
        ex = sample_arith_example(rng, depth=rng.choice(depths))
        if ex.canonical_hash not in eval_hashes:
            exs.append(ex)
    return exs


def parse_arith_cot_answer(gen_text: str) -> str:
    m = re.search(r"答え[：:]\s*([0-9]+)", gen_text)
    return m.group(1).strip() if m else ""


def encode_stateful_arith_warp_batch(
    examples,
    names: list[str],
    name_tok_ids: list[int],
    digit_tok_ids: list[int],
    tokenizer,
    stride: int = 2,
):
    """2-token Markovian checkpoint encoding: (node, value) pairs jumping by `stride` hops."""
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    seqs, ckpt_positions, flat_final, flat_shape = [], [], [], []

    for ex in examples:
        chain = list(ex.chain)
        states = list(ex.states)
        ckpt_idx = build_warp_checkpoints(chain, stride)
        prompt_ids = build_stateful_arith_warp_prompt_ids(ex, names, name_tok_ids, digit_tok_ids, tokenizer)

        tail_ids: list[int] = []
        for p in ckpt_idx[1:]:
            tail_ids.append(name_tok_ids[chain[p]])
            tail_ids.append(digit_tok_ids[states[p]])

        seq = prompt_ids + tail_ids
        d0_pos = len(prompt_ids) - 1
        positions: list[int] = []

        for j, idx_pos in enumerate(ckpt_idx):
            d_pos = d0_pos + 2 * j
            if j < len(ckpt_idx) - 1:
                nxt_pos = ckpt_idx[j + 1]
                # 1. At current digit token -> predict next checkpoint node
                positions.append(d_pos)
                flat_final.append(name_tok_ids[chain[nxt_pos]])
                flat_shape.append([name_tok_ids[chain[min(idx_pos + t, nxt_pos)]] for t in range(1, stride + 1)])
                # 2. At next node token -> predict next checkpoint arithmetic value
                positions.append(d_pos + 1)
                flat_final.append(digit_tok_ids[states[nxt_pos]])
                flat_shape.append([digit_tok_ids[states[min(idx_pos + t, nxt_pos)]] for t in range(1, stride + 1)])
            else:
                # 3. At terminal final digit token -> predict EOS (local halting check!)
                positions.append(d_pos)
                flat_final.append(eos_id)
                flat_shape.append([eos_id] * stride)

        seqs.append(seq)
        ckpt_positions.append(positions)

    bsz = len(seqs)
    ml = max(len(s) for s in seqs)
    input_ids = torch.full((bsz, ml), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, ml), dtype=torch.long)
    ckpt_mask = torch.zeros((bsz, ml), dtype=torch.bool)
    for i, (s, pl) in enumerate(zip(seqs, ckpt_positions)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, : len(s)] = 1
        for p in pl:
            ckpt_mask[i, p] = True

    return input_ids, attn_mask, ckpt_mask, torch.tensor(flat_final, dtype=torch.long), torch.tensor(flat_shape, dtype=torch.long)


def sample_stateful_arith_batch(rng: random.Random, batch_size: int, depths: list[int], eval_hashes: set[str]):
    exs = []
    while len(exs) < batch_size:
        ex = sample_stateful_arith_example(rng, depth=rng.choice(depths), num_nodes=16)
        if ex.canonical_hash not in eval_hashes:
            exs.append(ex)
    return exs


@torch.no_grad()
def eval_arith_cot_split(model, examples, tokenizer, device, anchored: bool = False, mode: str = "unnumbered", names=None, max_new_tokens: int = 96, n_latency: int = 40):
    model.eval()
    cor = 0
    d_cor: dict[int, int] = {}
    d_tot: dict[int, int] = {}
    gen_lens: list[int] = []
    samples = []

    def _prompt(ex):
        return format_stateful_arith_cot_pair(ex, names)[0] if mode == "stateful" else format_arith_cot_pair(ex, anchored=anchored)[0]

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    for i in range(0, len(examples), 32):
        chunk = examples[i : i + 32]
        prompts = [_prompt(ex) for ex in chunk]
        enc = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        in_len = enc["input_ids"].size(1)
        out_ids = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        for j, ex in enumerate(chunk):
            gen_ids = out_ids[j, in_len:]
            eos_pos = (gen_ids == tokenizer.eos_token_id).nonzero(as_tuple=False)
            n_tok = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else int(gen_ids.numel())
            gen_lens.append(n_tok)
            gen_txt = tokenizer.decode(gen_ids[:n_tok], skip_special_tokens=True)
            ok = int(parse_arith_cot_answer(gen_txt) == str(ex.final_val))
            cor += ok
            d_tot[ex.depth] = d_tot.get(ex.depth, 0) + 1
            d_cor[ex.depth] = d_cor.get(ex.depth, 0) + ok
            if len(samples) < 5:
                samples.append({"depth": ex.depth, "gold": ex.final_val, "pred_text": gen_txt, "correct": bool(ok)})
    tokenizer.padding_side = orig_side

    lat_count = min(n_latency, len(examples))
    sample = examples[:lat_count]
    for ex in sample[:3]:
        enc = tokenizer(_prompt(ex), return_tensors="pt").to(device)
        _ = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for ex in sample:
        enc = tokenizer(_prompt(ex), return_tensors="pt").to(device)
        _ = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    if device.type == "cuda":
        torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, lat_count)

    return {
        "accuracy": round(cor / len(examples), 4),
        "by_depth": {str(d): round(d_cor[d] / d_tot[d], 4) for d in sorted(d_tot)},
        "mean_gen_tokens": round(sum(gen_lens) / len(gen_lens), 2),
        "lat_ms": round(lat_ms, 2),
        "samples": samples,
    }


@torch.no_grad()
def eval_arith_warp_split(
    model,
    examples,
    digit_tok_ids: list[int],
    tokenizer,
    device: torch.device,
    is_turbo: bool,
    is_auto: bool = False,
    anchored: bool = False,
    mode: str = "unnumbered",
    names: list[str] | None = None,
    name_tok_ids: list[int] | None = None,
    num_loops: int = 3,
    max_new_tokens: int = 24,
    n_latency: int = 40,
    record_samples: int = 15,
):
    model.eval()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    id_to_tok = {tid: str(d) for d, tid in enumerate(digit_tok_ids)}
    if names and name_tok_ids:
        for nm, tid in zip(names, name_tok_ids):
            id_to_tok[tid] = nm
    use_bf16 = device.type == "cuda"

    def _run_one(ex):
        if mode == "stateful":
            p_ids = build_stateful_arith_warp_prompt_ids(ex, names, name_tok_ids, digit_tok_ids, tokenizer)
        else:
            p_ids = build_arith_warp_prompt_ids(ex, digit_tok_ids, tokenizer, anchored=anchored)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        if is_auto:
            res = model.generate_auto_warp(x, eos_id, num_loops=num_loops, max_new_tokens_on=max_new_tokens, max_new_tokens_off=1, use_cache=True)
            return res["generated_ids"], res["n_tokens"], bool(res["turbo_activated"])
        if is_turbo:
            gen, n = model.generate_warp(x, eos_id, num_loops=num_loops, max_new_tokens=max_new_tokens, use_cache=True)
            return gen, n, True
        am = torch.ones_like(x)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model.generate(input_ids=x, attention_mask=am, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_id)
        gen = out[0, x.size(1) :].tolist()
        if eos_id in gen:
            gen = gen[: gen.index(eos_id) + 1]
        return gen, len(gen), True

    for ex in examples[:3]:
        _ = _run_one(ex)
    if device.type == "cuda":
        torch.cuda.synchronize()

    cor = recall = 0
    d_cor: dict[int, int] = {}
    d_tot: dict[int, int] = {}
    gen_lens: list[int] = []
    lat_total = 0.0
    lat_n = min(n_latency, len(examples))
    samples = []

    for i, ex in enumerate(examples):
        if i < lat_n:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen_ids, n_tok, act = _run_one(ex)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_total += (time.perf_counter() - t0) * 1000.0
        else:
            gen_ids, n_tok, act = _run_one(ex)

        pred = parse_warp_sink_token(gen_ids, eos_id)
        ok = int(pred == digit_tok_ids[ex.final_val])
        cor += ok
        recall += int(act)
        gen_lens.append(n_tok)
        d_tot[ex.depth] = d_tot.get(ex.depth, 0) + 1
        d_cor[ex.depth] = d_cor.get(ex.depth, 0) + ok
        if len(samples) < record_samples:
            trace = [("<EOS>" if tid == eos_id else id_to_tok.get(tid, f"<{tid}>")) for tid in gen_ids]
            entry = {"depth": ex.depth, "ops": list(ex.ops), "gold_states": list(ex.states), "pred_trace": trace, "correct": bool(ok), "n_tokens": n_tok}
            if mode == "stateful" and names:
                entry["gold_nodes"] = [names[n] for n in ex.chain]
            samples.append(entry)

    return {
        "accuracy": round(cor / len(examples), 4),
        "recall": round(recall / len(examples), 4),
        "by_depth": {str(d): round(d_cor[d] / d_tot[d], 4) for d in sorted(d_tot)},
        "mean_gen_tokens": round(sum(gen_lens) / len(gen_lens), 2),
        "lat_ms": round(lat_total / max(1, lat_n), 2),
        "samples": samples,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Milestone 6: Arithmetic Generalization & Multi-Task Auto-Warp")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--core-start", type=int, default=8)
    p.add_argument("--core-end", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--mt-steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-eval", type=int, default=120)
    p.add_argument("--anchored", action="store_true", default=False)
    p.add_argument("--mode", type=str, default="unnumbered", choices=["unnumbered", "stateful"])
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--only-turbo", action="store_true", default=False)
    p.add_argument("--part", type=str, default="all", choices=["a", "b", "all"])
    p.add_argument("--tag", type=str, default="v1_unnumbered")
    p.add_argument("--out-dir", type=str, default="runs/m6_generalization_qwen05b_ja")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    eos_id = tokenizer.eos_token_id

    names, name_tok_ids = select_entity_names(tokenizer, "ja", k=16)
    digit_tok_ids = select_digit_token_ids(tokenizer)
    print(f"Digits 0..9 token IDs: {digit_tok_ids} | mode={args.mode} | anchored={args.anchored} | part={args.part} | tag={args.tag}", flush=True)

    # Disjoint arithmetic splits
    if args.mode == "stateful":
        a_id = generate_stateful_arith_split(args.n_eval, [2, 3, 4, 5], args.seed * 10 + 31, num_nodes=16)
        ah1 = {e.canonical_hash for e in a_id}
        a_ood = generate_stateful_arith_split(args.n_eval, [6, 7, 8, 9], args.seed * 10 + 32, num_nodes=16, exclude_hashes=ah1)
        ah2 = ah1 | {e.canonical_hash for e in a_ood}
        a_ext = generate_stateful_arith_split(args.n_eval, [10, 11, 12, 13], args.seed * 10 + 33, num_nodes=16, exclude_hashes=ah2)
        a_counts = verify_disjoint_stateful_arith_splits(a_id=a_id, a_ood=a_ood, a_ext=a_ext)
        a_hashes = ah2 | {e.canonical_hash for e in a_ext}
    else:
        a_id = generate_arith_split(args.n_eval, [2, 3, 4, 5], args.seed * 10 + 31)
        ah1 = {e.canonical_hash for e in a_id}
        a_ood = generate_arith_split(args.n_eval, [6, 7, 8, 9], args.seed * 10 + 32, exclude_hashes=ah1)
        ah2 = ah1 | {e.canonical_hash for e in a_ood}
        a_ext = generate_arith_split(args.n_eval, [10, 11, 12, 13], args.seed * 10 + 33, exclude_hashes=ah2)
        a_counts = verify_disjoint_arith_splits(a_id=a_id, a_ood=a_ood, a_ext=a_ext)
        a_hashes = ah2 | {e.canonical_hash for e in a_ext}

    # Disjoint pointer splits
    p_id = generate_pointer_split(args.n_eval, [1, 2, 3, 4], args.seed * 10 + 11, num_nodes=16)
    ph1 = {e.canonical_hash for e in p_id}
    p_ood = generate_pointer_split(args.n_eval, [5, 6, 7, 8], args.seed * 10 + 12, num_nodes=16, exclude_hashes=ph1)
    ph2 = ph1 | {e.canonical_hash for e in p_ood}
    p_ext = generate_pointer_split(args.n_eval, [9, 10, 11, 12], args.seed * 10 + 13, num_nodes=16, exclude_hashes=ph2)
    p_counts = verify_disjoint_pointer_splits(p_id=p_id, p_ood=p_ood, p_ext=p_ext)
    p_hashes = ph2 | {e.canonical_hash for e in p_ext}
    print(f"Disjoint Arith: {a_counts} | Pointer: {p_counts}", flush=True)

    # Base PPL & probe logits
    base_ref = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16).to(device).eval()
    base_ppl = compute_general_ppl(lambda x, am: base_ref(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_JA_TEXTS, device)
    probe_enc = tokenizer(GENERAL_JA_TEXTS[:2], padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        ref_probe_logits = base_ref(input_ids=probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], use_cache=False).logits.clone()
    print(f"Base General JA PPL: {base_ppl:.4f}", flush=True)
    del base_ref
    torch.cuda.empty_cache()

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(range(args.core_start, args.core_end)),
        lora_dropout=0.0, bias="none",
    )

    out_dir = Path(args.out_dir) / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"summary_{args.tag}.json"
    summary: dict = {
        "args": vars(args),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "base_general_ppl": base_ppl,
        "part_a": {},
        "part_b_multitask": {},
    }

    def _save():
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # =========================================================================
    # PART A: Pure New-Domain Showdown (Japanese Sequential Arithmetic)
    # =========================================================================
    if args.part in ("a", "all"):
        # Helper closures switching cleanly between unnumbered and stateful modes
        def _sample_a(rng_obj, depths_list):
            if args.mode == "stateful":
                return sample_stateful_arith_batch(rng_obj, args.batch_size, depths_list, a_hashes)
            return sample_arith_batch(rng_obj, args.batch_size, depths_list, a_hashes)

        def _cot_pair(ex):
            if args.mode == "stateful":
                return format_stateful_arith_cot_pair(ex, names)
            return format_arith_cot_pair(ex, anchored=args.anchored)

        def _encode_a_warp(exs_list):
            if args.mode == "stateful":
                return encode_stateful_arith_warp_batch(exs_list, names, name_tok_ids, digit_tok_ids, tokenizer, stride=args.stride)
            return encode_arith_warp_batch(exs_list, digit_tok_ids, tokenizer, stride=args.stride, anchored=args.anchored)

        cot_max_toks = 96 if args.mode == "stateful" else 64
        warp_max_toks = 32 if (args.mode == "stateful" and args.stride == 1) else (24 if args.mode == "stateful" else 16)
        turbo_loops = args.stride + 1

        if not args.only_turbo:
            # A1: arith_full_cot_lora
            set_seed(args.seed)
            base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
            m_cot = get_peft_model(base, lora_cfg).to(device)
            opt = torch.optim.AdamW([p_ for p_ in m_cot.parameters() if p_.requires_grad], lr=args.lr, weight_decay=0.01)
            rng = random.Random(args.seed * 100 + 31)
            t0 = time.perf_counter()
            print(f"\n=== [Part A 1/3] arith_full_cot_lora ({args.max_steps} steps, mode={args.mode}) ===", flush=True)
            for step in range(1, args.max_steps + 1):
                m_cot.train()
                depths = arith_curriculum(step, args.max_steps)
                exs = _sample_a(rng, depths)
                full_s, lbl_s = [], []
                for ex in exs:
                    pt, tt = _cot_pair(ex)
                    pids = tokenizer.encode(pt, add_special_tokens=True)
                    tids = tokenizer.encode(tt, add_special_tokens=False) + [eos_id]
                    full_s.append(pids + tids)
                    lbl_s.append([-100] * len(pids) + tids)
                ml = max(len(s) for s in full_s)
                x = torch.full((len(exs), ml), tokenizer.pad_token_id, dtype=torch.long)
                am = torch.zeros((len(exs), ml), dtype=torch.long)
                lbl = torch.full((len(exs), ml), -100, dtype=torch.long)
                for i, (s, l) in enumerate(zip(full_s, lbl_s)):
                    x[i, : len(s)] = torch.tensor(s)
                    am[i, : len(s)] = 1
                    lbl[i, : len(l)] = torch.tensor(l)
                x, am, lbl = x.to(device), am.to(device), lbl.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = m_cot(input_ids=x, attention_mask=am, labels=lbl, use_cache=False).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m_cot.parameters(), 1.0)
                opt.step()
                if step % 200 == 0 or step == args.max_steps:
                    print(f"[arith_cot] step {step:4d}/{args.max_steps} D={depths} loss={loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

            ppl = compute_general_ppl(lambda x, am: m_cot(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_JA_TEXTS, device)
            r_id = eval_arith_cot_split(m_cot, a_id, tokenizer, device, anchored=args.anchored, mode=args.mode, names=names, max_new_tokens=cot_max_toks)
            r_ood = eval_arith_cot_split(m_cot, a_ood, tokenizer, device, anchored=args.anchored, mode=args.mode, names=names, max_new_tokens=cot_max_toks)
            r_ext = eval_arith_cot_split(m_cot, a_ext, tokenizer, device, anchored=args.anchored, mode=args.mode, names=names, max_new_tokens=cot_max_toks)
            print(f"--> arith_full_cot_lora: PPL={ppl:.4f} ({ppl-base_ppl:+.4f}) | ID={r_id['accuracy']:.4f} | OOD={r_ood['accuracy']:.4f} ({r_ood['mean_gen_tokens']}t, {r_ood['lat_ms']}ms) | EXT={r_ext['accuracy']:.4f} ({r_ext['mean_gen_tokens']}t, {r_ext['lat_ms']}ms)", flush=True)
            summary["part_a"]["arith_full_cot_lora"] = {"general_ppl": ppl, "ppl_delta": round(ppl - base_ppl, 4), "id": r_id, "ood": r_ood, "ext": r_ext, "train_seconds": round(time.perf_counter() - t0, 1)}
            _save()
            del m_cot, base
            torch.cuda.empty_cache()

            # A2: arith_standard_warp (T=1, KV-cache)
            set_seed(args.seed)
            base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
            m_sw = get_peft_model(base, lora_cfg).to(device)
            opt = torch.optim.AdamW([p_ for p_ in m_sw.parameters() if p_.requires_grad], lr=args.lr, weight_decay=0.01)
            rng = random.Random(args.seed * 100 + 31)
            t0 = time.perf_counter()
            print(f"\n=== [Part A 2/3] arith_standard_warp{args.stride} ({args.max_steps} steps, mode={args.mode}) ===", flush=True)
            for step in range(1, args.max_steps + 1):
                m_sw.train()
                depths = arith_curriculum(step, args.max_steps)
                exs = _sample_a(rng, depths)
                x, am, cm, ft, _ = _encode_a_warp(exs)
                x, am, cm, ft = x.to(device), am.to(device), cm.to(device), ft.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = F.cross_entropy(m_sw(input_ids=x, attention_mask=am, use_cache=False).logits[cm], ft)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m_sw.parameters(), 1.0)
                opt.step()
                if step % 200 == 0 or step == args.max_steps:
                    print(f"[arith_std_warp{args.stride}] step {step:4d}/{args.max_steps} D={depths} loss={loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

            ppl = compute_general_ppl(lambda x, am: m_sw(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_JA_TEXTS, device)
            r_id = eval_arith_warp_split(m_sw, a_id, digit_tok_ids, tokenizer, device, is_turbo=False, anchored=args.anchored, mode=args.mode, names=names, name_tok_ids=name_tok_ids, max_new_tokens=warp_max_toks)
            r_ood = eval_arith_warp_split(m_sw, a_ood, digit_tok_ids, tokenizer, device, is_turbo=False, anchored=args.anchored, mode=args.mode, names=names, name_tok_ids=name_tok_ids, max_new_tokens=warp_max_toks)
            r_ext = eval_arith_warp_split(m_sw, a_ext, digit_tok_ids, tokenizer, device, is_turbo=False, anchored=args.anchored, mode=args.mode, names=names, name_tok_ids=name_tok_ids, max_new_tokens=warp_max_toks)
            print(f"--> arith_standard_warp{args.stride}: PPL={ppl:.4f} ({ppl-base_ppl:+.4f}) | ID={r_id['accuracy']:.4f} | OOD={r_ood['accuracy']:.4f} ({r_ood['mean_gen_tokens']}t, {r_ood['lat_ms']}ms) | EXT={r_ext['accuracy']:.4f} ({r_ext['mean_gen_tokens']}t, {r_ext['lat_ms']}ms)", flush=True)
            summary["part_a"][f"arith_standard_warp{args.stride}"] = {"general_ppl": ppl, "ppl_delta": round(ppl - base_ppl, 4), "id": r_id, "ood": r_ood, "ext": r_ext, "train_seconds": round(time.perf_counter() - t0, 1)}
            _save()
            del m_sw, base
            torch.cuda.empty_cache()

        # A3: arith_turbo_warpK (K=args.stride, T=args.stride+1, ZeroForgettingTurboLM + Fast Merged-Core KV-cache)
        tw_key = f"arith_turbo_warp{args.stride}"
        set_seed(args.seed)
        base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
        peft_tw = get_peft_model(base, lora_cfg)
        m_tw = ZeroForgettingTurboLM(peft_tw, core_start=args.core_start, core_end=args.core_end, preserve_manifold_norm=True).to(device)
        tparams = [p_ for p_ in m_tw.parameters() if p_.requires_grad]
        opt = torch.optim.AdamW(tparams, lr=args.lr, weight_decay=0.01)
        rng = random.Random(args.seed * 100 + 31)
        t0 = time.perf_counter()
        print(f"\n=== [Part A 3/3] {tw_key} (stride={args.stride}, T={turbo_loops}, {args.max_steps} steps, mode={args.mode}) ===", flush=True)
        for step in range(1, args.max_steps + 1):
            m_tw.train()
            depths = arith_curriculum(step, args.max_steps)
            exs = _sample_a(rng, depths)
            x, am, cm, ft, st = _encode_a_warp(exs)
            x, am, cm, ft, st = x.to(device), am.to(device), cm.to(device), ft.to(device), st.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = m_tw(x, attention_mask=am, num_loops=turbo_loops, return_all_steps=True)
                floss = F.cross_entropy(out["logits"][cm], ft)
                sloss = sum(F.cross_entropy(out["all_logits"][t][cm], st[:, t - 1]) for t in range(1, turbo_loops)) / args.stride
                loss = 0.5 * floss + 0.5 * sloss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tparams, 1.0)
            opt.step()
            if step % 200 == 0 or step == args.max_steps:
                print(f"[{tw_key}] step {step:4d}/{args.max_steps} D={depths} loss={loss.item():.4f} (fl={floss.item():.4f} sl={sloss.item():.4f}) ({time.perf_counter()-t0:.1f}s)", flush=True)

        m_tw.eval()
        with torch.no_grad():
            post_t1 = m_tw(probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], num_loops=1)["logits"]
            max_diff = float((ref_probe_logits - post_t1).abs().max().item())
        ppl = compute_general_ppl(lambda x, am: m_tw(x, attention_mask=am, num_loops=1)["logits"], tokenizer, GENERAL_JA_TEXTS, device)
        m_tw.enable_fast_inference()
        r_id = eval_arith_warp_split(m_tw, a_id, digit_tok_ids, tokenizer, device, is_turbo=True, anchored=args.anchored, mode=args.mode, names=names, name_tok_ids=name_tok_ids, num_loops=turbo_loops, max_new_tokens=warp_max_toks)
        r_ood = eval_arith_warp_split(m_tw, a_ood, digit_tok_ids, tokenizer, device, is_turbo=True, anchored=args.anchored, mode=args.mode, names=names, name_tok_ids=name_tok_ids, num_loops=turbo_loops, max_new_tokens=warp_max_toks)
        r_ext = eval_arith_warp_split(m_tw, a_ext, digit_tok_ids, tokenizer, device, is_turbo=True, anchored=args.anchored, mode=args.mode, names=names, name_tok_ids=name_tok_ids, num_loops=turbo_loops, max_new_tokens=warp_max_toks)
        print(f"--> {tw_key}: PPL={ppl:.4f} ({ppl-base_ppl:+.4f}, diff={max_diff:.6f}) | ID={r_id['accuracy']:.4f} | OOD={r_ood['accuracy']:.4f} ({r_ood['mean_gen_tokens']}t, {r_ood['lat_ms']}ms) | EXT={r_ext['accuracy']:.4f} ({r_ext['mean_gen_tokens']}t, {r_ext['lat_ms']}ms)", flush=True)
        print(f"    OOD by depth: {r_ood['by_depth']} | EXT by depth: {r_ext['by_depth']}", flush=True)
        summary["part_a"][tw_key] = {
            "stride": args.stride, "num_loops": turbo_loops,
            "general_ppl": ppl, "ppl_delta": round(ppl - base_ppl, 4),
            "post_train_t1_max_logit_diff": max_diff,
            "id": r_id, "ood": r_ood, "ext": r_ext, "train_seconds": round(time.perf_counter() - t0, 1),
        }
        _save()
        del m_tw, peft_tw, base
        torch.cuda.empty_cache()

    # =========================================================================
    # PART B: Unified Multi-Task Zero-Forgetting Auto-Warp (Pointer + Arithmetic + General JA)
    # =========================================================================
    if args.part in ("b", "all"):
        set_seed(args.seed)
        base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
        peft_mt = get_peft_model(base, lora_cfg)
        turbo_mt = ZeroForgettingTurboLM(peft_mt, core_start=args.core_start, core_end=args.core_end, preserve_manifold_norm=True).to(device)
        auto_mt = AutoTurboLM(turbo_mt, router_bottleneck=64).to(device)
        tparams = [p_ for p_ in turbo_mt.parameters() if p_.requires_grad]
        opt = torch.optim.AdamW(tparams, lr=args.lr, weight_decay=0.01)
        p_rng = random.Random(args.seed * 100 + 7)
        a_rng = random.Random(args.seed * 100 + 31)
        t0 = time.perf_counter()
        print(f"\n=== [Part B] Unified Multi-Task turbo_warp2 ({args.mt_steps} steps, mode={args.mode}) ===", flush=True)
        for step in range(1, args.mt_steps + 1):
            turbo_mt.train()
            use_arith = (step % 2 == 0)
            if use_arith:
                depths = arith_curriculum(step, args.mt_steps)
                if args.mode == "stateful":
                    exs = sample_stateful_arith_batch(a_rng, args.batch_size, depths, a_hashes)
                    x, am, cm, ft, st = encode_stateful_arith_warp_batch(exs, names, name_tok_ids, digit_tok_ids, tokenizer, stride=2)
                else:
                    exs = sample_arith_batch(a_rng, args.batch_size, depths, a_hashes)
                    x, am, cm, ft, st = encode_arith_warp_batch(exs, digit_tok_ids, tokenizer, stride=2, anchored=args.anchored)
            else:
                depths = curriculum_depths(step, args.mt_steps)
                exs = sample_online_batch(p_rng, args.batch_size, depths, p_hashes)
                x, am, cm, ft, st = encode_warp_batch(exs, names, name_tok_ids, tokenizer, stride=2)
            x, am, cm, ft, st = x.to(device), am.to(device), cm.to(device), ft.to(device), st.to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = turbo_mt(x, attention_mask=am, num_loops=3, return_all_steps=True)
                floss = F.cross_entropy(out["logits"][cm], ft)
                sloss = sum(F.cross_entropy(out["all_logits"][t][cm], st[:, t - 1]) for t in range(1, 3)) / 2
                loss = 0.5 * floss + 0.5 * sloss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tparams, 1.0)
            opt.step()
            if step % 200 == 0 or step == args.mt_steps:
                tag_t = "ARITH" if use_arith else "PTR  "
                print(f"[MT {tag_t}] step {step:4d}/{args.mt_steps} D={depths} loss={loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Train unified 58K Pass-0 Entry Router (60 PTR + 60 ARITH vs 65 General/Hard Negatives)
        print("\n=== [Part B] Training Unified Pass-0 Entry Router (58,369 params) ===", flush=True)
        r_ptr_exs = generate_pointer_split(60, [1, 2, 3, 4], args.seed * 10 + 51, num_nodes=16, exclude_hashes=p_hashes)
        if args.mode == "stateful":
            r_arith_exs = generate_stateful_arith_split(60, [2, 3, 4, 5], args.seed * 10 + 52, num_nodes=16, exclude_hashes=a_hashes)
        else:
            r_arith_exs = generate_arith_split(60, [2, 3, 4, 5], args.seed * 10 + 52, exclude_hashes=a_hashes)
        neg_all = TRAIN_GENERAL_NORMAL + TRAIN_GENERAL_HARD_NEG + TRAIN_ROUTE_HARD_NEG + TRAIN_ARITH_HARD_NEG

        auto_mt.eval()
        h_list, y_list = [], []
        with torch.no_grad():
            for ex in r_ptr_exs:
                x = torch.tensor([build_warp_prompt_ids(ex, names, name_tok_ids, tokenizer)], dtype=torch.long, device=device)
                h0_q, *_ = auto_mt.extract_pass0_state(x, None)
                h_list.append(h0_q.float().cpu()); y_list.append(1.0)
            for ex in r_arith_exs:
                if args.mode == "stateful":
                    pids_a = build_stateful_arith_warp_prompt_ids(ex, names, name_tok_ids, digit_tok_ids, tokenizer)
                else:
                    pids_a = build_arith_warp_prompt_ids(ex, digit_tok_ids, tokenizer, anchored=args.anchored)
                x = torch.tensor([pids_a], dtype=torch.long, device=device)
                h0_q, *_ = auto_mt.extract_pass0_state(x, None)
                h_list.append(h0_q.float().cpu()); y_list.append(1.0)
            for txt in neg_all:
                enc = tokenizer(txt, return_tensors="pt").to(device)
                h0_q, *_ = auto_mt.extract_pass0_state(enc["input_ids"], enc["attention_mask"])
                h_list.append(h0_q.float().cpu()); y_list.append(0.0)

        H_tr = torch.cat(h_list, dim=0).to(device)
        Y_tr = torch.tensor(y_list, dtype=torch.float32, device=device)
        r_opt = torch.optim.AdamW(auto_mt.entry_router.parameters(), lr=2e-3, weight_decay=0.05)
        for _ in range(200):
            auto_mt.entry_router.train()
            r_opt.zero_grad(set_to_none=True)
            r_loss = F.binary_cross_entropy_with_logits(auto_mt.entry_router(H_tr), Y_tr)
            r_loss.backward()
            r_opt.step()
        auto_mt.eval()
        with torch.no_grad():
            tr_acc = ((torch.sigmoid(auto_mt.entry_router(H_tr)) >= 0.5).float() == Y_tr).float().mean().item()
        print(f"[MT Router] loss={r_loss.item():.5f} train_acc={tr_acc:.4f} (pos=120, neg={len(neg_all)})", flush=True)

        # Save unified checkpoint
        ckpt_mt = out_dir / f"multitask_auto_warp_{args.tag}.pt"
        torch.save({k: v.detach().cpu() for k, v in auto_mt.state_dict().items() if ("lora_" in k or "turbo_adapter" in k or "entry_router" in k)}, ckpt_mt)

        # Zero-forgetting check
        with torch.no_grad():
            post_t1 = turbo_mt(probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], num_loops=1)["logits"]
            mt_diff = float((ref_probe_logits - post_t1).abs().max().item())

        ppl_fp = 0
        def _mt_ppl_fn(x, am):
            nonlocal ppl_fp
            res = auto_mt.infer_single(x, am, max_loops=3, router_thresh=0.5, halting_mode="latent_gate", min_turbo_loops=3, halt_thresh=1.1)
            ppl_fp += int(res["turbo_activated"])
            return res["logits"]
        mt_ppl = compute_general_ppl(_mt_ppl_fn, tokenizer, GENERAL_JA_TEXTS, device)

        # Enable fast merged-core inference for full evaluation
        turbo_mt.enable_fast_inference()

        # General JA 40 unseen prompts (12 normal + 12 ptr hard + 6 route hard + 10 arith hard)
        gen_groups = [
            ("normal", EVAL_GENERAL_NORMAL),
            ("ptr_hard_neg", EVAL_GENERAL_HARD_NEG),
            ("route_hard_neg", EVAL_ROUTE_HARD_NEG),
            ("arith_hard_neg", EVAL_ARITH_HARD_NEG),
        ]
        gen_res = {}
        tot_fp = 0
        for gname, texts in gen_groups:
            fp = 0
            for txt in texts:
                enc = tokenizer(txt, return_tensors="pt").to(device)
                res = auto_mt.generate_auto_warp(enc["input_ids"], eos_id, num_loops=3, max_new_tokens_on=16, max_new_tokens_off=1, use_cache=True)
                fp += int(res["turbo_activated"])
            tot_fp += fp
            gen_res[gname] = {"fp": fp, "n": len(texts)}
            print(f"  MT General {gname:16s}: FP={fp}/{len(texts)}", flush=True)

        # Pointer Chasing splits
        def _eval_mt_ptr(exs):
            cor = rec = 0
            toks, lats = [], []
            d_c: dict[int, int] = {}; d_t: dict[int, int] = {}
            for i, ex in enumerate(exs):
                x = torch.tensor([build_warp_prompt_ids(ex, names, name_tok_ids, tokenizer)], dtype=torch.long, device=device)
                if device.type == "cuda": torch.cuda.synchronize()
                t1 = time.perf_counter()
                res = auto_mt.generate_auto_warp(x, eos_id, num_loops=3, max_new_tokens_on=16, max_new_tokens_off=1, use_cache=True)
                if device.type == "cuda": torch.cuda.synchronize()
                if i < 40: lats.append((time.perf_counter() - t1) * 1000.0)
                ok = int(parse_warp_sink_token(res["generated_ids"], eos_id) == name_tok_ids[ex.sink])
                cor += ok; rec += int(res["turbo_activated"]); toks.append(res["n_tokens"])
                d_t[ex.depth] = d_t.get(ex.depth, 0) + 1; d_c[ex.depth] = d_c.get(ex.depth, 0) + ok
            return {
                "accuracy": round(cor / len(exs), 4),
                "recall": round(rec / len(exs), 4),
                "mean_gen_tokens": round(sum(toks) / len(toks), 2),
                "lat_ms": round(sum(lats) / len(lats), 2),
                "by_depth": {str(d): round(d_c[d] / d_t[d], 4) for d in sorted(d_t)},
            }

        mt_p_id = _eval_mt_ptr(p_id)
        mt_p_ood = _eval_mt_ptr(p_ood)
        mt_p_ext = _eval_mt_ptr(p_ext)
        mt_warp_toks = 24 if args.mode == "stateful" else 16
        mt_a_id = eval_arith_warp_split(auto_mt, a_id, digit_tok_ids, tokenizer, device, is_turbo=True, is_auto=True, anchored=args.anchored, mode=args.mode, names=names, name_tok_ids=name_tok_ids, max_new_tokens=mt_warp_toks, record_samples=5)
        mt_a_ood = eval_arith_warp_split(auto_mt, a_ood, digit_tok_ids, tokenizer, device, is_turbo=True, is_auto=True, anchored=args.anchored, mode=args.mode, names=names, name_tok_ids=name_tok_ids, max_new_tokens=mt_warp_toks, record_samples=5)
        mt_a_ext = eval_arith_warp_split(auto_mt, a_ext, digit_tok_ids, tokenizer, device, is_turbo=True, is_auto=True, anchored=args.anchored, mode=args.mode, names=names, name_tok_ids=name_tok_ids, max_new_tokens=mt_warp_toks, record_samples=5)

        print(f"--> MT General: FP={tot_fp}/40 | PPL={mt_ppl:.4f} ({mt_ppl-base_ppl:+.4f}, ppl_fp={ppl_fp}/8) | T=1 diff={mt_diff:.6f}", flush=True)
        print(f"--> MT Pointer: ID={mt_p_id['accuracy']:.4f} (rec={mt_p_id['recall']:.2f}) | OOD={mt_p_ood['accuracy']:.4f} ({mt_p_ood['lat_ms']}ms) | EXT={mt_p_ext['accuracy']:.4f} ({mt_p_ext['lat_ms']}ms)", flush=True)
        print(f"--> MT Arith  : ID={mt_a_id['accuracy']:.4f} (rec={mt_a_id['recall']:.2f}) | OOD={mt_a_ood['accuracy']:.4f} ({mt_a_ood['lat_ms']}ms) | EXT={mt_a_ext['accuracy']:.4f} ({mt_a_ext['lat_ms']}ms)", flush=True)

        summary["part_b_multitask"] = {
            "general_ppl": mt_ppl,
            "ppl_delta": round(mt_ppl - base_ppl, 4),
            "ppl_fp": ppl_fp,
            "post_train_t1_max_logit_diff": mt_diff,
            "general_40_fp": tot_fp,
            "general_groups": gen_res,
            "pointer": {"id": mt_p_id, "ood": mt_p_ood, "ext": mt_p_ext},
            "arithmetic": {"id": mt_a_id, "ood": mt_a_ood, "ext": mt_a_ext},
            "train_seconds": round(time.perf_counter() - t0, 1),
        }
        turbo_mt.disable_fast_inference()
        _save()

    print(f"\nSaved Milestone 6 summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
