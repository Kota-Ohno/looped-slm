"""Milestone 2: Zero-Forgetting Thinking Turbo Button vs Standard LoRA vs CoT.

Supports both English (e.g. HuggingFaceTB/SmolLM2-135M) and Japanese
(e.g. Qwen/Qwen2.5-0.5B-Instruct) pretrained SLMs.

Measures four dimensions under identical 0-leakage online data:
1. General Knowledge Forgetting: Perplexity delta on general prose (Turbo OFF
   T=1 is guaranteed 0.0000 delta and 0.000000 bitwise logit diff!).
2. ID Accuracy (D=1..3) and OOD Depth Extrapolation (D=4..6).
3. Deep Loop Stability (T=1, 2, 3, 4, 6, 8) via Manifold-Scale-Preserving Blending.
4. Real Single-Query Wall-Clock Latency (ms/query) & Generated Tokens:
   Turbo ON (1-token latent answer) vs CoT (multi-token autoregressive trace).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from looped_slm.tasks.pointer_chasing import _sample_pointer_example, generate_pointer_split
from looped_slm.trainer import set_seed
from looped_slm.turbo import ZeroForgettingTurboLM


EN_NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Henry",
    "Ivan", "Jack", "Kate", "Liam", "Mia", "Noah", "Owen", "Paul",
    "Quinn", "Rose", "Sam", "Tom", "Uma", "Victor", "Wendy", "Zoe",
]

JA_NAMES = [
    "東京", "大阪", "京都", "札幌", "福岡", "仙台", "広島", "横浜",
    "神戸", "奈良", "金沢", "長崎", "沖縄", "千葉", "静岡", "新潟",
    "長野", "熊本", "岡山", "浜松", "青森", "秋田", "岩手", "福島",
]

GENERAL_EN_TEXTS = [
    "Photosynthesis is the process by which green plants convert sunlight into chemical energy stored in glucose.",
    "The Roman Republic transitioned into the Roman Empire following the rise of Augustus in 27 BCE.",
    "In computer science, a hash table provides average constant-time lookup by mapping keys to array indices.",
    "Water boils at 100 degrees Celsius at standard atmospheric pressure because its vapor pressure matches ambient pressure.",
    "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions, covering roughly one-third of the surface.",
    "Newton's second law of motion states that the net force acting on an object equals its mass times acceleration.",
    "DNA consists of two complementary strands wound into a double helix, encoding genetic instructions using four bases.",
    "Classical music in the Baroque era featured ornate counterpoint, as exemplified by Johann Sebastian Bach.",
    "Operating systems manage hardware resources, schedule processes, and provide virtual memory isolation for applications.",
    "Plate tectonics explains how Earth's lithosphere moves slowly over the asthenosphere, causing earthquakes and volcanism.",
]

GENERAL_JA_TEXTS = [
    "光合成は植物が太陽光のエネルギーを利用して二酸化炭素と水から有機物を合成する重要な反応である。",
    "日本の四季は春・夏・秋・冬に分かれ、季節ごとの気候の変化が食文化や伝統行事に深く根付いている。",
    "コンピュータの記憶装置には高速な主記憶装置と大容量の補助記憶装置があり、階層構造で性能を引き出している。",
    "江戸時代には参勤交代や街道の整備が進み、全国的な物流と都市文化が大きく発展した。",
    "地震波には縦波のP波と横波のS波があり、到達時間の差から震源までの距離を推定することができる。",
    "統計学では標本から母集団の性質を推定する際に、信頼区間や仮説検定を用いて不確実性を評価する。",
    "免疫系は外部から侵入した細菌やウイルスを識別し、抗体や白血球の働きによって生体を防御する。",
    "鉄道網の発達は都市間の移動時間を大幅に短縮し、通勤圏の拡大と産業の集積を促した。",
]


def select_entity_names(tokenizer, lang: str, k: int = 16) -> tuple[list[str], list[int]]:
    pool = EN_NAMES if lang == "en" else JA_NAMES
    prefix = " " if lang == "en" else ""
    names, ids = [], []
    for name in pool:
        toks = tokenizer.encode(prefix + name, add_special_tokens=False)
        if len(toks) == 1:
            names.append(name)
            ids.append(toks[0])
        if len(names) == k:
            break
    if len(names) < k:
        # Fallback for JA tokenizers where 2-kanji cities might be 2 tokens: use single kanji/katakana
        if lang == "ja":
            fallback = list("春夏秋冬山川海森星月花鳥風雪雲雨光音色夢")
            for ch in fallback:
                toks = tokenizer.encode(ch, add_special_tokens=False)
                if len(toks) == 1 and ch not in names:
                    names.append(ch)
                    ids.append(toks[0])
                if len(names) == k:
                    break
    assert len(names) == k, f"Only found {len(names)}/{k} single-token names for lang={lang}"
    return names, ids


def get_chain(ex) -> list[int]:
    nxt = {u: v for u, v in ex.edges}
    chain = [ex.src]
    while chain[-1] in nxt:
        chain.append(nxt[chain[-1]])
    return chain


def format_direct_prompt(ex, names: list[str], lang: str) -> str:
    if lang == "en":
        rules = ". ".join(f"{names[u]} leads to {names[v]}" for u, v in ex.edges)
        return f"Rules: {rules}. Starting from {names[ex.src]}, the final destination is"
    rules = "。".join(f"{names[u]}は{names[v]}につながる" for u, v in ex.edges)
    return f"規則：{rules}。{names[ex.src]}から出発したときの最終地点は"


def format_cot_pair(ex, names: list[str], lang: str) -> tuple[str, str]:
    chain = get_chain(ex)
    if lang == "en":
        rules = ". ".join(f"{names[u]} leads to {names[v]}" for u, v in ex.edges)
        prompt = f"Rules: {rules}. Trace from {names[ex.src]}:"
        trace = " " + " -> ".join(names[n] for n in chain) + f". Final: {names[ex.sink]}"
        return prompt, trace
    rules = "。".join(f"{names[u]}は{names[v]}につながる" for u, v in ex.edges)
    prompt = f"規則：{rules}。{names[ex.src]}から順にたどると："
    trace = "→".join(names[n] for n in chain) + f"。最終：{names[ex.sink]}"
    return prompt, trace


def encode_direct_batch(examples, names: list[str], name_tok_ids: list[int], tokenizer, lang: str, max_turbo_steps: int = 1):
    prompts = [format_direct_prompt(ex, names, lang) for ex in examples]
    enc = tokenizer(prompts, padding=True, return_tensors="pt")
    input_ids = enc["input_ids"]
    attn_mask = enc["attention_mask"]
    ans_pos = attn_mask.sum(dim=1) - 1
    targets = torch.tensor([name_tok_ids[ex.sink] for ex in examples], dtype=torch.long)
    depths = [ex.depth for ex in examples]

    # step_targets[:, k] = chain[min(k+1, D)] for turbo pass k=0..max_turbo_steps-1 (loop t=k+1)
    trajs = []
    for ex in examples:
        chain = get_chain(ex)
        trajs.append([name_tok_ids[chain[min(step_i, ex.depth)]] for step_i in range(1, max_turbo_steps + 1)])
    step_targets = torch.tensor(trajs, dtype=torch.long)
    return input_ids, attn_mask, ans_pos, targets, depths, step_targets


@torch.no_grad()
def compute_general_ppl(model_fn, tokenizer, texts: list[str], device: torch.device) -> float:
    total_nll = 0.0
    total_toks = 0
    for txt in texts:
        enc = tokenizer(txt, return_tensors="pt")
        x = enc["input_ids"].to(device)
        am = enc["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model_fn(x, am)
        shift_logits = logits[:, :-1, :].float()
        shift_labels = x[:, 1:]
        nll = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1), reduction="sum")
        total_nll += nll.item()
        total_toks += shift_labels.numel()
    return round(math.exp(total_nll / max(1, total_toks)), 4)


@torch.no_grad()
def eval_direct_sweep(model, examples, names, name_tok_ids, tokenizer, lang, device, sweep_loops: list[int], batch_size: int = 32):
    model.eval()
    max_t = max(sweep_loops)
    cor = {t: 0 for t in sweep_loops}
    tot = {t: 0 for t in sweep_loops}
    d_cor = {t: {} for t in sweep_loops}
    d_tot = {t: {} for t in sweep_loops}

    for i in range(0, len(examples), batch_size):
        chunk = examples[i : i + batch_size]
        x, am, pos, y, depths, _ = encode_direct_batch(chunk, names, name_tok_ids, tokenizer, lang, max_turbo_steps=1)
        x, am, pos, y = x.to(device), am.to(device), pos.to(device), y.to(device)
        bi = torch.arange(x.size(0), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if isinstance(model, ZeroForgettingTurboLM):
                out = model(x, attention_mask=am, num_loops=max_t, return_all_steps=True)
                all_logits = out["all_logits"]
            else:
                all_logits = [model(input_ids=x, attention_mask=am, use_cache=False).logits]

        for t in sweep_loops:
            preds = all_logits[t - 1][bi, pos].argmax(dim=-1)
            matches = (preds == y).tolist()
            cor[t] += sum(matches)
            tot[t] += len(matches)
            for d, ok in zip(depths, matches):
                d_tot[t][d] = d_tot[t].get(d, 0) + 1
                d_cor[t][d] = d_cor[t].get(d, 0) + int(ok)

    return {
        str(t): {
            "accuracy": round(cor[t] / max(1, tot[t]), 4),
            "by_depth": {str(d): round(d_cor[t][d] / max(1, d_tot[t][d]), 4) for d in sorted(d_tot[t])},
        }
        for t in sweep_loops
    }


@torch.no_grad()
def benchmark_direct_latency(model, examples, names, name_tok_ids, tokenizer, lang, device, num_loops: int, n_queries: int = 50) -> dict:
    model.eval()
    sample = examples[:n_queries]
    # Warmup
    for ex in sample[:5]:
        x, am, _, _, _, _ = encode_direct_batch([ex], names, name_tok_ids, tokenizer, lang)
        x, am = x.to(device), am.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if isinstance(model, ZeroForgettingTurboLM):
                _ = model(x, attention_mask=am, num_loops=num_loops)
            else:
                _ = model(input_ids=x, attention_mask=am, use_cache=False)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for ex in sample:
        x, am, _, _, _, _ = encode_direct_batch([ex], names, name_tok_ids, tokenizer, lang)
        x, am = x.to(device), am.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if isinstance(model, ZeroForgettingTurboLM):
                _ = model(x, attention_mask=am, num_loops=num_loops)
            else:
                _ = model(input_ids=x, attention_mask=am, use_cache=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {"ms_per_query": round(elapsed_ms / len(sample), 2), "mean_gen_tokens": 1.0}


def parse_cot_answer(gen_text: str, lang: str) -> str:
    if lang == "en":
        m = re.search(r"Final:\s*([A-Za-z]+)", gen_text)
        return m.group(1).strip() if m else ""
    m = re.search(r"最終[：:]\s*([^\s。.\n]+)", gen_text)
    return m.group(1).strip() if m else ""


@torch.no_grad()
def eval_cot_and_latency(model, examples, names, tokenizer, lang, device, n_latency: int = 50, max_new_tokens: int = 48) -> tuple[dict, dict]:
    model.eval()
    cor = 0
    d_cor: dict[int, int] = {}
    d_tot: dict[int, int] = {}
    gen_tokens_list: list[int] = []

    # Batched evaluation for accuracy (left-padding for generation)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    for i in range(0, len(examples), 32):
        chunk = examples[i : i + 32]
        prompts = [format_cot_pair(ex, names, lang)[0] for ex in chunk]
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
            # Count tokens until EOS
            eos_pos = (gen_ids == tokenizer.eos_token_id).nonzero(as_tuple=False)
            n_tok = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else int(gen_ids.numel())
            gen_tokens_list.append(n_tok)
            gen_txt = tokenizer.decode(gen_ids[:n_tok], skip_special_tokens=True)
            pred_name = parse_cot_answer(gen_txt, lang)
            ok = int(pred_name == names[ex.sink])
            cor += ok
            d_tot[ex.depth] = d_tot.get(ex.depth, 0) + 1
            d_cor[ex.depth] = d_cor.get(ex.depth, 0) + ok
    tokenizer.padding_side = orig_side

    # Single-query latency benchmark (batch_size=1, realistic local SLM serving)
    sample = examples[:n_latency]
    for ex in sample[:3]:
        p_txt = format_cot_pair(ex, names, lang)[0]
        enc = tokenizer(p_txt, return_tensors="pt").to(device)
        _ = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    lat_toks = []
    for ex in sample:
        p_txt = format_cot_pair(ex, names, lang)[0]
        enc = tokenizer(p_txt, return_tensors="pt").to(device)
        in_l = enc["input_ids"].size(1)
        out_ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        lat_toks.append(int(out_ids.size(1) - in_l))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    acc_res = {
        "accuracy": round(cor / max(1, len(examples)), 4),
        "by_depth": {str(d): round(d_cor[d] / max(1, d_tot[d]), 4) for d in sorted(d_tot)},
        "mean_gen_tokens": round(sum(gen_tokens_list) / max(1, len(gen_tokens_list)), 1),
    }
    lat_res = {
        "ms_per_query": round(elapsed_ms / len(sample), 2),
        "mean_gen_tokens": round(sum(lat_toks) / max(1, len(lat_toks)), 1),
    }
    return acc_res, lat_res


def main() -> None:
    p = argparse.ArgumentParser(description="Milestone 2: Zero-Forgetting Turbo Button vs Standard LoRA vs CoT")
    p.add_argument("--model-id", type=str, default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--lang", type=str, default="en", choices=["en", "ja"])
    p.add_argument("--core-start", type=int, default=10)
    p.add_argument("--core-end", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--only-turbo", action="store_true", default=False)
    p.add_argument("--include-ffn-lora", action="store_true", default=False)
    p.add_argument("--turbo-max-t", type=int, default=8)
    p.add_argument("--out-dir", type=str, default="runs/m2_turbo_smollm2")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model_id} (lang={args.lang}) on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    names, name_tok_ids = select_entity_names(tokenizer, args.lang, k=16)
    print(f"Selected 16 entity names: {names}", flush=True)
    general_texts = GENERAL_EN_TEXTS if args.lang == "en" else GENERAL_JA_TEXTS

    val_ex = generate_pointer_split(300, [1, 2, 3], args.seed * 10 + 2, num_nodes=16)
    va_h = {e.canonical_hash for e in val_ex}
    ood_ex = generate_pointer_split(300, [4, 5, 6], args.seed * 10 + 3, num_nodes=16, exclude_hashes=va_h)
    eval_hashes = va_h | {e.canonical_hash for e in ood_ex}

    # 0. Unmodified Base Perplexity & Reference Logits
    base_ref = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16).to(device)
    base_ref.eval()
    base_ppl = compute_general_ppl(lambda x, am: base_ref(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, general_texts, device)
    probe_enc = tokenizer(general_texts[:2], padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        ref_probe_logits = base_ref(input_ids=probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], use_cache=False).logits.clone()
    print(f"Base General-Domain PPL: {base_ppl:.4f}", flush=True)
    del base_ref
    torch.cuda.empty_cache()

    out_dir = Path(args.out_dir) / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if (args.only_turbo and summary_path.exists())
        else {
            "args": vars(args),
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "base_general_ppl": base_ppl,
            "models": {},
        }
    )

    lora_layers = list(range(args.core_start, args.core_end))
    target_mods = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if args.include_ffn_lora:
        target_mods += ["gate_proj", "up_proj", "down_proj"]
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=target_mods,
        layers_to_transform=lora_layers,
        lora_dropout=0.0,
        bias="none",
    )

    cot_lat = summary["models"].get("cot_lora", {}).get("latency", {"ms_per_query": 0.0})
    if not args.only_turbo:
        # =========================================================================
        # Model 1: Standard LoRA (Direct 1-token answer)
        # =========================================================================
        set_seed(args.seed)
        base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
        std_model = get_peft_model(base, lora_cfg).to(device)
        std_trainable = sum(p_.numel() for p_ in std_model.parameters() if p_.requires_grad)
        print(f"\n=== [1/3] Training standard_lora (trainable={std_trainable:,}) ===", flush=True)
        opt = torch.optim.AdamW([p_ for p_ in std_model.parameters() if p_.requires_grad], lr=args.lr, weight_decay=0.01)
        rng = random.Random(args.seed * 100 + 7)
        t0 = time.perf_counter()
        for step in range(1, args.max_steps + 1):
            std_model.train()
            depths = [1] if step <= args.max_steps // 4 else ([1, 2] if step <= args.max_steps // 2 else [1, 2, 3])
            exs = []
            while len(exs) < args.batch_size:
                ex = _sample_pointer_example(rng, depth=rng.choice(depths), num_nodes=16, num_distractor_chains=2)
                if ex is not None and ex.canonical_hash not in eval_hashes:
                    exs.append(ex)
            x, am, pos, y, _, _ = encode_direct_batch(exs, names, name_tok_ids, tokenizer, args.lang)
            x, am, pos, y = x.to(device), am.to(device), pos.to(device), y.to(device)
            bi = torch.arange(x.size(0), device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = std_model(input_ids=x, attention_mask=am, use_cache=False).logits[bi, pos]
                loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(std_model.parameters(), 1.0)
            opt.step()
            if step % args.eval_every == 0 or step == args.max_steps:
                vr = eval_direct_sweep(std_model, val_ex, names, name_tok_ids, tokenizer, args.lang, device, [1])
                print(f"[standard_lora] step {step:3d}/{args.max_steps} loss={loss.item():.4f} val_id={vr['1']['accuracy']:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        std_ppl = compute_general_ppl(lambda x, am: std_model(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, general_texts, device)
        std_id = eval_direct_sweep(std_model, val_ex, names, name_tok_ids, tokenizer, args.lang, device, [1])
        std_ood = eval_direct_sweep(std_model, ood_ex, names, name_tok_ids, tokenizer, args.lang, device, [1])
        std_lat = benchmark_direct_latency(std_model, ood_ex, names, name_tok_ids, tokenizer, args.lang, device, num_loops=1)
        print(f"--> standard_lora: PPL={std_ppl:.4f} (delta={std_ppl-base_ppl:+.4f}) | ID={std_id['1']['accuracy']:.4f} | OOD={std_ood['1']['accuracy']:.4f} {std_ood['1']['by_depth']} | {std_lat['ms_per_query']} ms/q", flush=True)
        summary["models"]["standard_lora"] = {
            "trainable_params": std_trainable,
            "general_ppl": std_ppl,
            "general_ppl_delta": round(std_ppl - base_ppl, 4),
            "eval_id": std_id,
            "eval_ood": std_ood,
            "latency": std_lat,
            "train_seconds": round(time.perf_counter() - t0, 1),
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        del std_model, base
        torch.cuda.empty_cache()

        # =========================================================================
        # Model 2: CoT LoRA (Explicit Text Chain-of-Thought)
        # =========================================================================
        set_seed(args.seed)
        base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
        cot_model = get_peft_model(base, lora_cfg).to(device)
        cot_trainable = sum(p_.numel() for p_ in cot_model.parameters() if p_.requires_grad)
        print(f"\n=== [2/3] Training cot_lora (trainable={cot_trainable:,}) ===", flush=True)
        opt = torch.optim.AdamW([p_ for p_ in cot_model.parameters() if p_.requires_grad], lr=args.lr, weight_decay=0.01)
        rng = random.Random(args.seed * 100 + 7)
        t0 = time.perf_counter()
        for step in range(1, args.max_steps + 1):
            cot_model.train()
            depths = [1] if step <= args.max_steps // 4 else ([1, 2] if step <= args.max_steps // 2 else [1, 2, 3])
            exs = []
            while len(exs) < args.batch_size:
                ex = _sample_pointer_example(rng, depth=rng.choice(depths), num_nodes=16, num_distractor_chains=2)
                if ex is not None and ex.canonical_hash not in eval_hashes:
                    exs.append(ex)

            # Build assistant-only masked CoT sequences
            full_seqs, label_seqs = [], []
            for ex in exs:
                p_txt, t_txt = format_cot_pair(ex, names, args.lang)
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
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = cot_model(input_ids=x, attention_mask=am, labels=lbl, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cot_model.parameters(), 1.0)
            opt.step()
            if step % args.eval_every == 0 or step == args.max_steps:
                print(f"[cot_lora] step {step:3d}/{args.max_steps} loss={loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        cot_ppl = compute_general_ppl(lambda x, am: cot_model(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, general_texts, device)
        cot_id, _ = eval_cot_and_latency(cot_model, val_ex, names, tokenizer, args.lang, device, n_latency=20)
        cot_ood, cot_lat = eval_cot_and_latency(cot_model, ood_ex, names, tokenizer, args.lang, device, n_latency=50)
        print(f"--> cot_lora: PPL={cot_ppl:.4f} (delta={cot_ppl-base_ppl:+.4f}) | ID={cot_id['accuracy']:.4f} | OOD={cot_ood['accuracy']:.4f} {cot_ood['by_depth']} | {cot_lat['ms_per_query']} ms/q ({cot_lat['mean_gen_tokens']} toks)", flush=True)
        summary["models"]["cot_lora"] = {
            "trainable_params": cot_trainable,
            "general_ppl": cot_ppl,
            "general_ppl_delta": round(cot_ppl - base_ppl, 4),
            "eval_id": cot_id,
            "eval_ood": cot_ood,
            "latency": cot_lat,
            "train_seconds": round(time.perf_counter() - t0, 1),
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        del cot_model, base
        torch.cuda.empty_cache()

        # =========================================================================
    # Model 3: Zero-Forgetting Thinking Turbo Button (T=1 OFF / T>=2 ON)
    # =========================================================================
    set_seed(args.seed)
    base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
    peft_turbo = get_peft_model(base, lora_cfg)
    turbo = ZeroForgettingTurboLM(peft_turbo, core_start=args.core_start, core_end=args.core_end, preserve_manifold_norm=True).to(device)
    turbo_trainable = sum(p_.numel() for p_ in turbo.parameters() if p_.requires_grad)
    print(f"\n=== [3/3] Training zero_forgetting_turbo (trainable={turbo_trainable:,}) ===", flush=True)
    opt = torch.optim.AdamW([p_ for p_ in turbo.parameters() if p_.requires_grad], lr=args.lr, weight_decay=0.01)
    rng = random.Random(args.seed * 100 + 7)
    loop_rng = random.Random(args.seed * 100 + 99)
    t0 = time.perf_counter()

    for step in range(1, args.max_steps + 1):
        turbo.train()
        if step <= args.max_steps // 4:
            depths, lmin, lmax = [1], 2, 3
        elif step <= args.max_steps // 2:
            depths, lmin, lmax = [1, 2], 3, 5
        else:
            depths, lmin, lmax = [1, 2, 3], 4, args.turbo_max_t

        t_loop = loop_rng.randint(lmin, lmax)
        exs = []
        while len(exs) < args.batch_size:
            ex = _sample_pointer_example(rng, depth=rng.choice(depths), num_nodes=16, num_distractor_chains=2)
            if ex is not None and ex.canonical_hash not in eval_hashes:
                exs.append(ex)

        # t_loop total passes = 1 frozen pass (t=0) + (t_loop - 1) turbo passes (t=1..t_loop-1)
        n_turbo = t_loop - 1
        x, am, pos, y, _, st = encode_direct_batch(exs, names, name_tok_ids, tokenizer, args.lang, max_turbo_steps=n_turbo)
        x, am, pos, y, st = x.to(device), am.to(device), pos.to(device), y.to(device), st.to(device)
        bi = torch.arange(x.size(0), device=device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = turbo(x, attention_mask=am, num_loops=t_loop, return_all_steps=True)
            floss = F.cross_entropy(out["logits"][bi, pos], y)
            # Shape each turbo pass t=1..t_loop-1 to decode chain[min(t, D)]
            sloss = sum(F.cross_entropy(out["all_logits"][t][bi, pos], st[:, t - 1]) for t in range(1, t_loop)) / n_turbo
            loss = 0.5 * floss + 0.5 * sloss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p_ for p_ in turbo.parameters() if p_.requires_grad], 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.max_steps:
            vr = eval_direct_sweep(turbo, val_ex, names, name_tok_ids, tokenizer, args.lang, device, [4])
            print(f"[zero_forgetting_turbo] step {step:3d}/{args.max_steps} D={depths} loss={loss.item():.4f} val_id(T=4)={vr['4']['accuracy']:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Verify post-training BITWISE Zero-Forgetting at T=1!
    turbo.eval()
    with torch.no_grad():
        post_t1_logits = turbo(probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], num_loops=1)["logits"]
        post_t1_max_diff = (ref_probe_logits - post_t1_logits).abs().max().item()
    turbo_off_ppl = compute_general_ppl(lambda x, am: turbo(x, attention_mask=am, num_loops=1)["logits"], tokenizer, general_texts, device)

    sweep = [1, 2, 3, 4, 5, 6, 8]
    turbo_id = eval_direct_sweep(turbo, val_ex, names, name_tok_ids, tokenizer, args.lang, device, sweep)
    turbo_ood = eval_direct_sweep(turbo, ood_ex, names, name_tok_ids, tokenizer, args.lang, device, sweep)
    lat_t1 = benchmark_direct_latency(turbo, ood_ex, names, name_tok_ids, tokenizer, args.lang, device, num_loops=1)
    lat_t4 = benchmark_direct_latency(turbo, ood_ex, names, name_tok_ids, tokenizer, args.lang, device, num_loops=4)
    lat_t6 = benchmark_direct_latency(turbo, ood_ex, names, name_tok_ids, tokenizer, args.lang, device, num_loops=6)

    print(f"\n--> zero_forgetting_turbo (Turbo OFF T=1): max_logit_diff={post_t1_max_diff:.6f}, PPL={turbo_off_ppl:.4f} (delta={turbo_off_ppl-base_ppl:+.4f})", flush=True)
    for t in sweep:
        print(f"    T={t} | ID(1-3)={turbo_id[str(t)]['accuracy']:.4f} {turbo_id[str(t)]['by_depth']} | OOD(4-6)={turbo_ood[str(t)]['accuracy']:.4f} {turbo_ood[str(t)]['by_depth']}", flush=True)
    print(f"    Latency: T=1 {lat_t1['ms_per_query']} ms/q | T=4 {lat_t4['ms_per_query']} ms/q | T=6 {lat_t6['ms_per_query']} ms/q (vs CoT {cot_lat['ms_per_query']} ms/q)", flush=True)

    summary["models"]["zero_forgetting_turbo"] = {
        "trainable_params": turbo_trainable,
        "post_train_t1_max_logit_diff": post_t1_max_diff,
        "general_ppl_turbo_off": turbo_off_ppl,
        "general_ppl_delta_turbo_off": round(turbo_off_ppl - base_ppl, 4),
        "eval_id": turbo_id,
        "eval_ood": turbo_ood,
        "latency": {"T1": lat_t1, "T4": lat_t4, "T6": lat_t6},
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete Milestone 2 showdown to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
