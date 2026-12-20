"""Milestone 11: Reviewer-Proof Causal Ablations, Live AST Calculator Decoding,
Format-Robust Bilingual Router, and 3-Seed Statistical Verification (McNemar's Test).

Stages (`--stage`):
  - phase1 : seed=42
      1. Eval saved M10 turbo checkpoints (`turbo_t2_beta07`, `turbo_t3_beta05`) with Live AST Calculator
         (+ raw `per_item_correct` on `turbo_t3_beta05` for exact 3-seed McNemar pooling)
      2. Matched-LR (`lr=2e-4`) causal controls:
         - `eq_short_lora_lr2e4` (All-24L LoRA r=16, 8.80M, Raw + Calc)
         - `core_eq_short_t1_s42` (Core [8..16) LoRA r=32, 5.87M, T=1 NO LOOP, Raw + Calc)
      3. Format-Robust Bilingual Pass-0 Router (+20 EN & +20 JA raw non-chat prose negatives)
  - phase2 : seeds 123 and 456 head-to-head causal pair (`core_eq_short_t1` vs `turbo_t3_beta05`)
      + exact 3-seed mean ± std & pooled 750-item paired McNemar exact two-sided p-value.
  - all    : runs phase1 then phase2.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from looped_slm.auto_turbo import AutoTurboLM
from looped_slm.calc_decode import generate_standard_with_calc, generate_turbo_with_calc
from looped_slm.tasks.gsm8k_utils import (
    classify_math_error,
    extract_equations_target,
    extract_gold_answer,
    extract_predicted_number,
    verify_disjoint_questions,
)
from looped_slm.trainer import set_seed
from looped_slm.turbo import ZeroForgettingTurboLM
from run_m2_turbo_vs_cot import GENERAL_EN_TEXTS, GENERAL_JA_TEXTS, compute_general_ppl
from run_m10_gsm8k_mgsm import (
    GEN_EN_HARD_NEG_TEST,
    GEN_EN_HARD_NEG_TRAIN,
    GEN_EN_TEST,
    GEN_EN_TRAIN,
    GEN_JA_HARD_NEG_TEST,
    GEN_JA_HARD_NEG_TRAIN,
    GEN_JA_TEST,
    GEN_JA_TRAIN,
    TARGET_MODULES,
    count_trainable_params,
    encode_sft_microbatch,
    extract_h0_batch,
    format_chat_prompt,
    get_lr,
    shifted_ce,
)

# Strictly disjoint raw non-chat prose negatives (never overlap with GENERAL_EN_TEXTS / GENERAL_JA_TEXTS)
RAW_PROSE_EN_TRAIN = [
    "The Amazon rainforest spans nine South American countries and contains roughly ten percent of known species.",
    "Wheat domestication began in the Fertile Crescent more than ten thousand years ago alongside early settlements.",
    "Submarine fiber-optic cables carry the vast majority of intercontinental internet traffic beneath the ocean floor.",
    "The violin belongs to the string family and produces sound when horsehair on a bow excites its tensioned strings.",
    "During the Edo period, woodblock printing known as ukiyo-e reached wide audiences across urban Japan.",
    "Coral reefs occupy less than one percent of the marine environment yet support around a quarter of ocean fish.",
    "Lithium-ion batteries store electrical energy by moving lithium ions between a graphite anode and a metal oxide cathode.",
    "Standard rail gauges vary across regions, requiring bogie adjustments or transshipment at certain international borders.",
    "Migratory songbirds often navigate across continents using a combination of celestial cues and Earth's magnetic field.",
    "Concrete hardens through hydration, a chemical reaction between Portland cement and water that forms interlocking crystals.",
    "Public libraries emerged as civic institutions granting residents broad access to books, periodicals, and reference archives.",
    "Atmospheric nitrogen makes up roughly seventy-eight percent of dry air, though most organisms cannot absorb it directly.",
    "Glacial retreat over the past century has reshaped alpine watersheds and altered seasonal river discharge patterns.",
    "In linguistics, tonal languages use pitch contour to distinguish lexical or grammatical meaning between otherwise identical syllables.",
    "Steel production commonly relies on basic oxygen furnaces to reduce carbon levels inside molten pig iron.",
    "Wetlands filter agricultural runoff, buffer coastal storm surges, and provide vital breeding grounds for waterfowl.",
    "Archival parchment made from animal hides proved far more durable in humid climates than ancient papyrus rolls.",
    "Modern weather satellites monitor infrared cloud tops continuously to track developing tropical cyclones offshore.",
    "Ceramic glazes melt in high-temperature kilns to form a glossy, impermeable glass layer bonded to clay bodies.",
    "Urban tree canopies reduce summertime heat island intensity through both direct shading and leaf transpiration.",
]

RAW_PROSE_JA_TRAIN = [
    "アマゾン熱帯雨林は南米の9か国にまたがり、世界の既知の生物種の約1割が生息するとされる。",
    "海底光ファイバーケーブルは、大陸間のインターネット通信の大半を深海底経由で支えている。",
    "湿原は農業排水をろ過し、沿岸の高潮被害を和らげるほか、多くの水鳥に繁殖の場を提供する。",
    "陶磁器の釉薬は高温の窯で溶け、素地の表面にガラス質の防水層を形成して耐久性を高める。",
    "渡り鳥は星座の位置や地球の磁場を手がかりに、数千キロメートルに及ぶ長距離移動を行う。",
    "コンクリートはセメントと水が化学反応を起こして結晶構造を作る水和反応によって硬化する。",
    "乾燥した大気の約78パーセントは窒素が占めるが、多くの生物はそのままの形では利用できない。",
    "浮世絵の多色摺り木版画は、江戸時代の町人文化の中で絵師・彫師・摺師の分業によって発展した。",
    "サンゴ礁は海の面積の1パーセント未満にすぎないが、海洋魚類の約4分の1に棲み処を与えている。",
    "リチウムイオン電池は、負極と正極の間をリチウムイオンが往復することで充放電を行う。",
    "気象衛星は赤外線センサーで雲の温度を継続的に観測し、台風の発達や進路の把握に役立てている。",
    "都市部の街路樹や公園の緑陰は、日射の遮断と蒸散作用によって夏のヒートアイランド現象を緩和する。",
    "公共図書館は地域の歴史資料や定期刊行物を収集・保存し、住民が自由に閲覧できる場を提供している。",
    "山岳氷河の後退は周囲の流域環境に変化をもたらし、春から夏にかけての河川流量にも影響を与える。",
    "声調言語では、同じ音節であっても音の高低の変化によって語彙や文法上の意味が区別される。",
    "製鉄所では転炉を用いて溶けた銑鉄に酸素を吹き込み、炭素量を調整して鋼を製造する。",
    "羊皮紙は古代のパピルスに比べて湿気や折れに強く、中世ヨーロッパの写本保存に広く用いられた。",
    "国際鉄道では国ごとに軌間が異なる場合があり、国境駅で台車を交換する設備が設けられることがある。",
    "バイオリンは馬の毛を張った弓で弦をこすり、その振動を共鳴胴で増幅させて音色を生み出す。",
    "小麦の栽培化は約1万年前の肥沃な三日月地帯で始まり、人類の定住生活の拡大を支えた。",
]


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value via binomial sum (no scipy dependency)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided sum: 2 * sum_{i=0..k} C(n, i) / 2^n, capped at 1.0
    # Compute in log-space when n is large to avoid float overflow.
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
        return min(1.0, 2.0 * tail)
    log_denom = n * math.log(2.0)
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom) for i in range(k + 1))
    return min(1.0, 2.0 * tail)


def summarize_records(records: list[dict], lat_subset_ms: list[float], calc_calls_list: Optional[list[int]] = None) -> dict:
    n = len(records)
    err_counts = Counter(r["error_type"] for r in records)
    n_correct = err_counts.get("correct", 0)
    mean_tokens = sum(r["n_tokens"] for r in records) / max(1, n)
    out = {
        "n": n,
        "correct": n_correct,
        "accuracy": round(n_correct / max(1, n), 4),
        "mean_tokens": round(mean_tokens, 2),
        "lat_subset_n": len(lat_subset_ms),
        "lat_ms_bsz1": round(sum(lat_subset_ms) / max(1, len(lat_subset_ms)), 1),
        "error_breakdown": {
            "correct": err_counts.get("correct", 0),
            "truncated": err_counts.get("truncated", 0),
            "no_number": err_counts.get("no_number", 0),
            "arithmetic_error": err_counts.get("arithmetic_error", 0),
            "setup_or_logic_error": err_counts.get("setup_or_logic_error", 0),
        },
        "per_item_correct": [1 if r["error_type"] == "correct" else 0 for r in records],
        "sample_wrong": [r for r in records if r["error_type"] != "correct"][:4],
    }
    if calc_calls_list is not None:
        out["mean_calc_calls"] = round(sum(calc_calls_list) / max(1, len(calc_calls_list)), 2)
    return out


@torch.no_grad()
def eval_standard_bsz1(
    model,
    tokenizer,
    prompts: list[str],
    golds: list[str],
    questions: list[str],
    device: torch.device,
    max_new_tokens: int = 128,
    n_latency: int = 20,
    use_calc: bool = False,
    label: str = "std",
) -> dict:
    model.eval()
    eos_id = tokenizer.eos_token_id
    # Warmup
    for k in range(min(3, len(prompts))):
        ids = tokenizer.encode(prompts[k], add_special_tokens=False, return_tensors="pt").to(device)
        if use_calc:
            _ = generate_standard_with_calc(model, tokenizer, ids, eos_id, max_new_tokens=min(16, max_new_tokens))
        else:
            _ = model.generate(input_ids=ids, max_new_tokens=min(16, max_new_tokens), do_sample=False, pad_token_id=eos_id, eos_token_id=eos_id)
    if device.type == "cuda":
        torch.cuda.synchronize()

    records: list[dict] = []
    lat_ms: list[float] = []
    calc_calls_all: list[int] = []
    for i, prompt in enumerate(prompts):
        ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt").to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if use_calc:
            out = generate_standard_with_calc(model, tokenizer, ids, eos_id, max_new_tokens=max_new_tokens)
            gen_ids = out["generated_ids"]
            n_toks = out["n_tokens"]
            calc_calls_all.append(out["calc_calls"])
        else:
            seq = model.generate(input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=eos_id, eos_token_id=eos_id)
            gen = seq[0, ids.size(1) :]
            eos_pos = (gen == eos_id).nonzero(as_tuple=False)
            n_toks = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else int(gen.numel())
            gen_ids = gen[:n_toks].tolist()
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if i < n_latency:
            lat_ms.append(elapsed_ms)

        hit_max = (eos_id not in gen_ids) and (n_toks >= max_new_tokens)
        txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
        pred_num = extract_predicted_number(txt)
        err = classify_math_error(txt, pred_num, golds[i], hit_max)
        records.append({
            "idx": i,
            "question": questions[i],
            "gold": golds[i],
            "pred": pred_num,
            "n_tokens": n_toks,
            "error_type": err,
            "output": txt[:400],
        })
        if (i + 1) % 50 == 0 or (i + 1) == len(prompts):
            acc = sum(1 for r in records if r["error_type"] == "correct") / len(records)
            print(f"    [{label}{' +calc' if use_calc else ''}] {i+1:3d}/{len(prompts)} acc={acc:.3f}", flush=True)

    return summarize_records(records, lat_ms, calc_calls_all if use_calc else None)


@torch.no_grad()
def eval_turbo_bsz1(
    turbo: ZeroForgettingTurboLM,
    tokenizer,
    prompts: list[str],
    golds: list[str],
    questions: list[str],
    device: torch.device,
    num_loops: int,
    max_new_tokens: int = 128,
    n_latency: int = 20,
    use_calc: bool = False,
    label: str = "turbo",
) -> dict:
    turbo.eval()
    eos_id = tokenizer.eos_token_id
    for k in range(min(3, len(prompts))):
        ids = tokenizer.encode(prompts[k], add_special_tokens=False, return_tensors="pt").to(device)
        if use_calc:
            _ = generate_turbo_with_calc(turbo, tokenizer, ids, eos_id, num_loops=num_loops, max_new_tokens=min(16, max_new_tokens))
        else:
            _ = turbo.generate_warp(ids, eos_token_id=eos_id, num_loops=num_loops, max_new_tokens=min(16, max_new_tokens), use_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    records: list[dict] = []
    lat_ms: list[float] = []
    calc_calls_all: list[int] = []
    for i, prompt in enumerate(prompts):
        ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt").to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if use_calc:
            out = generate_turbo_with_calc(turbo, tokenizer, ids, eos_id, num_loops=num_loops, max_new_tokens=max_new_tokens)
            gen_ids = out["generated_ids"]
            n_toks = out["n_tokens"]
            calc_calls_all.append(out["calc_calls"])
        else:
            gen_ids, n_toks = turbo.generate_warp(ids, eos_token_id=eos_id, num_loops=num_loops, max_new_tokens=max_new_tokens, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if i < n_latency:
            lat_ms.append(elapsed_ms)

        hit_max = (eos_id not in gen_ids) and (n_toks >= max_new_tokens)
        txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
        pred_num = extract_predicted_number(txt)
        err = classify_math_error(txt, pred_num, golds[i], hit_max)
        records.append({
            "idx": i,
            "question": questions[i],
            "gold": golds[i],
            "pred": pred_num,
            "n_tokens": n_toks,
            "error_type": err,
            "output": txt[:400],
        })
        if (i + 1) % 50 == 0 or (i + 1) == len(prompts):
            acc = sum(1 for r in records if r["error_type"] == "correct") / len(records)
            print(f"    [{label}{' +calc' if use_calc else ''}] {i+1:3d}/{len(prompts)} acc={acc:.3f}", flush=True)

    return summarize_records(records, lat_ms, calc_calls_all if use_calc else None)


def train_lora_control(
    arm_key: str,
    model_id: str,
    train_items: list[dict],
    tokenizer,
    gsm_prompts: list[str],
    gsm_golds: list[str],
    gsm_questions: list[str],
    mgsm_prompts: list[str],
    mgsm_golds: list[str],
    mgsm_questions: list[str],
    base_ppl_en: float,
    base_ppl_ja: float,
    core_only: bool,
    core_start: int,
    core_end: int,
    lr: float,
    steps: int,
    micro_batch: int,
    grad_accum: int,
    seed: int,
    n_latency: int,
    device: torch.device,
) -> dict:
    mode_desc = f"Core [{core_start}..{core_end}) r=32 T=1" if core_only else "All-24L r=16 T=1"
    print(f"\n=== [{arm_key}] Training ({mode_desc}, lr={lr}, steps={steps}, seed={seed}) ===", flush=True)
    set_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    lora_kwargs = dict(
        r=32 if core_only else 16,
        lora_alpha=64 if core_only else 32,
        target_modules=TARGET_MODULES,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    if core_only:
        lora_kwargs["layers_to_transform"] = list(range(core_start, core_end))
    peft_model = get_peft_model(base, LoraConfig(**lora_kwargs)).to(device)
    n_trainable = count_trainable_params(peft_model)
    print(f"  [{arm_key}] trainable params = {n_trainable:,}", flush=True)

    params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warmup_steps = min(40, max(10, steps // 10))
    rng = random.Random(seed * 101 + 17)
    eos_id = tokenizer.eos_token_id
    t0 = time.perf_counter()
    loss_hist: list[float] = []

    for step in range(1, steps + 1):
        peft_model.train()
        cur_lr = get_lr(step, steps, lr, warmup_steps=warmup_steps, min_lr=1e-5)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch_items = [train_items[rng.randrange(len(train_items))] for _ in range(micro_batch)]
            x, am, lbl = encode_sft_microbatch(batch_items, "eq_short", tokenizer, eos_id)
            x, am, lbl = x.to(device), am.to(device), lbl.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = peft_model(input_ids=x, attention_mask=am, use_cache=False).logits
                loss = shifted_ce(logits, lbl) / grad_accum
            loss.backward()
            step_loss += float(loss.item())
            del logits, loss
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        loss_hist.append(step_loss)
        if step % 25 == 0 and device.type == "cuda":
            torch.cuda.empty_cache()
        if step % 100 == 0 or step == steps:
            print(f"  [{arm_key}] step {step:4d}/{steps} lr={cur_lr:.2e} loss={sum(loss_hist[-50:])/len(loss_hist[-50:]):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    train_s = round(time.perf_counter() - t0, 1)
    merged = peft_model.merge_and_unload().eval()
    del peft_model

    ppl_en = compute_general_ppl(lambda x, am: merged(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_EN_TEXTS, device)
    ppl_ja = compute_general_ppl(lambda x, am: merged(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_JA_TEXTS, device)
    en_raw = eval_standard_bsz1(merged, tokenizer, gsm_prompts, gsm_golds, gsm_questions, device, max_new_tokens=128, n_latency=n_latency, use_calc=False, label=f"{arm_key}:en")
    ja_raw = eval_standard_bsz1(merged, tokenizer, mgsm_prompts, mgsm_golds, mgsm_questions, device, max_new_tokens=128, n_latency=n_latency, use_calc=False, label=f"{arm_key}:ja")
    en_calc = eval_standard_bsz1(merged, tokenizer, gsm_prompts, gsm_golds, gsm_questions, device, max_new_tokens=128, n_latency=n_latency, use_calc=True, label=f"{arm_key}:en")
    ja_calc = eval_standard_bsz1(merged, tokenizer, mgsm_prompts, mgsm_golds, mgsm_questions, device, max_new_tokens=128, n_latency=n_latency, use_calc=True, label=f"{arm_key}:ja")

    print(
        f"--> [{arm_key}] PPL_EN={ppl_en:.4f} ({ppl_en-base_ppl_en:+.4f}) PPL_JA={ppl_ja:.4f} ({ppl_ja-base_ppl_ja:+.4f}) | "
        f"EN Raw={100*en_raw['accuracy']:.1f}% Calc={100*en_calc['accuracy']:.1f}% | "
        f"JA Raw={100*ja_raw['accuracy']:.1f}% Calc={100*ja_calc['accuracy']:.1f}%",
        flush=True,
    )
    del merged, base
    torch.cuda.empty_cache()
    return {
        "arm": arm_key,
        "seed": seed,
        "core_only": core_only,
        "num_loops": 1,
        "lr": lr,
        "trainable_params": n_trainable,
        "train_seconds": train_s,
        "final_loss": round(sum(loss_hist[-50:]) / len(loss_hist[-50:]), 5),
        "ppl_en": ppl_en,
        "ppl_en_delta": round(ppl_en - base_ppl_en, 4),
        "ppl_ja": ppl_ja,
        "ppl_ja_delta": round(ppl_ja - base_ppl_ja, 4),
        "gsm8k_en_raw": en_raw,
        "mgsm_ja_raw": ja_raw,
        "gsm8k_en_calc": en_calc,
        "mgsm_ja_calc": ja_calc,
    }


def train_turbo_t3_seed(
    arm_key: str,
    model_id: str,
    core_start: int,
    core_end: int,
    train_items: list[dict],
    tokenizer,
    gsm_prompts: list[str],
    gsm_golds: list[str],
    gsm_questions: list[str],
    mgsm_prompts: list[str],
    mgsm_golds: list[str],
    mgsm_questions: list[str],
    base_ppl_en: float,
    base_ppl_ja: float,
    probe_enc: dict[str, torch.Tensor],
    ref_probe_logits: torch.Tensor,
    steps: int,
    micro_batch: int,
    grad_accum: int,
    seed: int,
    n_latency: int,
    out_dir: Path,
    device: torch.device,
    lr: float = 2e-4,
    adapter_lr: float = 1e-3,
    gate_lr: float = 3e-3,
    init_beta: float = 0.5,
    num_loops: int = 3,
) -> dict:
    print(f"\n=== [{arm_key}] Training (Core [{core_start}..{core_end}) T={num_loops}, init_beta={init_beta}, seed={seed}) ===", flush=True)
    set_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, target_modules=TARGET_MODULES,
        layers_to_transform=list(range(core_start, core_end)),
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, lora_cfg)
    turbo = ZeroForgettingTurboLM(peft_model, core_start=core_start, core_end=core_end, preserve_manifold_norm=True, init_beta=init_beta).to(device)
    n_trainable = count_trainable_params(turbo)
    print(f"  [{arm_key}] trainable params = {n_trainable:,}", flush=True)

    gate_names = {"turbo_adapter.alpha", "turbo_adapter.beta"}
    lora_params = [p for n, p in turbo.named_parameters() if p.requires_grad and not n.startswith("turbo_adapter.")]
    gate_params = [p for n, p in turbo.named_parameters() if p.requires_grad and n in gate_names]
    proj_params = [p for n, p in turbo.named_parameters() if p.requires_grad and n.startswith("turbo_adapter.") and n not in gate_names]
    params = lora_params + proj_params + gate_params
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr},
            {"params": proj_params, "lr": adapter_lr},
            {"params": gate_params, "lr": gate_lr},
        ],
        weight_decay=0.01,
    )
    warmup_steps = min(40, max(10, steps // 10))
    rng = random.Random(seed * 101 + 17)
    eos_id = tokenizer.eos_token_id
    t0 = time.perf_counter()
    loss_hist: list[float] = []

    for step in range(1, steps + 1):
        turbo.train()
        cur_lr = get_lr(step, steps, lr, warmup_steps=warmup_steps, min_lr=1e-5)
        opt.param_groups[0]["lr"] = cur_lr
        opt.param_groups[1]["lr"] = get_lr(step, steps, adapter_lr, warmup_steps=warmup_steps, min_lr=adapter_lr * 0.05)
        opt.param_groups[2]["lr"] = get_lr(step, steps, gate_lr, warmup_steps=warmup_steps, min_lr=gate_lr * 0.1)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch_items = [train_items[rng.randrange(len(train_items))] for _ in range(micro_batch)]
            x, am, lbl = encode_sft_microbatch(batch_items, "eq_short", tokenizer, eos_id)
            x, am, lbl = x.to(device), am.to(device), lbl.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = turbo(x, attention_mask=am, num_loops=num_loops, return_all_steps=True)
                loss_final = shifted_ce(out["all_logits"][num_loops - 1], lbl)
                loss_inter = sum(shifted_ce(out["all_logits"][t], lbl) for t in range(1, num_loops - 1)) / (num_loops - 2)
                loss = (0.7 * loss_final + 0.3 * loss_inter) / grad_accum
            loss.backward()
            step_loss += float(loss.item())
            del out, loss
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        loss_hist.append(step_loss)
        if step % 25 == 0 and device.type == "cuda":
            torch.cuda.empty_cache()
        if step % 100 == 0 or step == steps:
            print(f"  [{arm_key}] step {step:4d}/{steps} lr={cur_lr:.2e} loss={sum(loss_hist[-50:])/len(loss_hist[-50:]):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    train_s = round(time.perf_counter() - t0, 1)
    turbo.eval()
    with torch.no_grad():
        ta = turbo.turbo_adapter
        tanh_abs_alpha = round(float(ta.alpha.float().tanh().abs().mean().item()), 4)
        tanh_beta = round(float(ta.beta.float().tanh().mean().item()), 4)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            post_t1 = turbo(probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], num_loops=1)["logits"]
        t1_diff = float((ref_probe_logits.float() - post_t1.float()).abs().max().item())

    ppl_en = compute_general_ppl(lambda x, am: turbo(x, attention_mask=am, num_loops=1)["logits"], tokenizer, GENERAL_EN_TEXTS, device)
    ppl_ja = compute_general_ppl(lambda x, am: turbo(x, attention_mask=am, num_loops=1)["logits"], tokenizer, GENERAL_JA_TEXTS, device)

    ckpt_path = out_dir / f"{arm_key}_trainable.pt"
    trainable_state = {k: v.detach().cpu() for k, v in turbo.state_dict().items() if "lora_" in k or k.startswith("turbo_adapter.")}
    torch.save(trainable_state, ckpt_path)

    turbo.enable_fast_inference()
    en_raw = eval_turbo_bsz1(turbo, tokenizer, gsm_prompts, gsm_golds, gsm_questions, device, num_loops=num_loops, n_latency=n_latency, use_calc=False, label=f"{arm_key}:en")
    ja_raw = eval_turbo_bsz1(turbo, tokenizer, mgsm_prompts, mgsm_golds, mgsm_questions, device, num_loops=num_loops, n_latency=n_latency, use_calc=False, label=f"{arm_key}:ja")
    en_calc = eval_turbo_bsz1(turbo, tokenizer, gsm_prompts, gsm_golds, gsm_questions, device, num_loops=num_loops, n_latency=n_latency, use_calc=True, label=f"{arm_key}:en")
    ja_calc = eval_turbo_bsz1(turbo, tokenizer, mgsm_prompts, mgsm_golds, mgsm_questions, device, num_loops=num_loops, n_latency=n_latency, use_calc=True, label=f"{arm_key}:ja")

    print(
        f"--> [{arm_key}] T=1 diff={t1_diff:.6f} tanh(b)={tanh_beta:.4f} PPL=({ppl_en:.4f},{ppl_ja:.4f}) | "
        f"EN Raw={100*en_raw['accuracy']:.1f}% Calc={100*en_calc['accuracy']:.1f}% | "
        f"JA Raw={100*ja_raw['accuracy']:.1f}% Calc={100*ja_calc['accuracy']:.1f}%",
        flush=True,
    )
    del turbo, peft_model, base
    torch.cuda.empty_cache()
    return {
        "arm": arm_key,
        "seed": seed,
        "num_loops": num_loops,
        "init_beta": init_beta,
        "lr": lr,
        "trainable_params": n_trainable,
        "learned_tanh_abs_alpha": tanh_abs_alpha,
        "learned_tanh_beta": tanh_beta,
        "train_seconds": train_s,
        "final_loss": round(sum(loss_hist[-50:]) / len(loss_hist[-50:]), 5),
        "post_train_t1_max_logit_diff": t1_diff,
        "ppl_en": ppl_en,
        "ppl_en_delta": round(ppl_en - base_ppl_en, 4),
        "ppl_ja": ppl_ja,
        "ppl_ja_delta": round(ppl_ja - base_ppl_ja, 4),
        "checkpoint": str(ckpt_path),
        "gsm8k_en_raw": en_raw,
        "mgsm_ja_raw": ja_raw,
        "gsm8k_en_calc": en_calc,
        "mgsm_ja_calc": ja_calc,
    }


def eval_saved_m10_turbo(
    arm_key: str,
    ckpt_path: Path,
    model_id: str,
    core_start: int,
    core_end: int,
    num_loops: int,
    init_beta: float,
    tokenizer,
    gsm_prompts: list[str],
    gsm_golds: list[str],
    gsm_questions: list[str],
    mgsm_prompts: list[str],
    mgsm_golds: list[str],
    mgsm_questions: list[str],
    n_latency: int,
    also_eval_raw: bool,
    device: torch.device,
) -> dict:
    print(f"\n=== [{arm_key}] Loading saved M10 checkpoint {ckpt_path} (T={num_loops}) ===", flush=True)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, target_modules=TARGET_MODULES,
        layers_to_transform=list(range(core_start, core_end)),
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, lora_cfg)
    turbo = ZeroForgettingTurboLM(peft_model, core_start=core_start, core_end=core_end, preserve_manifold_norm=True, init_beta=init_beta).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    turbo.load_state_dict(state, strict=False)
    turbo.enable_fast_inference()

    res: dict = {"arm": arm_key, "seed": 42, "num_loops": num_loops, "init_beta": init_beta, "checkpoint": str(ckpt_path)}
    if also_eval_raw:
        res["gsm8k_en_raw"] = eval_turbo_bsz1(turbo, tokenizer, gsm_prompts, gsm_golds, gsm_questions, device, num_loops=num_loops, n_latency=n_latency, use_calc=False, label=f"{arm_key}:en")
        res["mgsm_ja_raw"] = eval_turbo_bsz1(turbo, tokenizer, mgsm_prompts, mgsm_golds, mgsm_questions, device, num_loops=num_loops, n_latency=n_latency, use_calc=False, label=f"{arm_key}:ja")
    res["gsm8k_en_calc"] = eval_turbo_bsz1(turbo, tokenizer, gsm_prompts, gsm_golds, gsm_questions, device, num_loops=num_loops, n_latency=n_latency, use_calc=True, label=f"{arm_key}:en")
    res["mgsm_ja_calc"] = eval_turbo_bsz1(turbo, tokenizer, mgsm_prompts, mgsm_golds, mgsm_questions, device, num_loops=num_loops, n_latency=n_latency, use_calc=True, label=f"{arm_key}:ja")

    msg = f"--> [{arm_key}] "
    if also_eval_raw:
        msg += f"EN Raw={100*res['gsm8k_en_raw']['accuracy']:.1f}% | JA Raw={100*res['mgsm_ja_raw']['accuracy']:.1f}% | "
    msg += (
        f"EN Calc={100*res['gsm8k_en_calc']['accuracy']:.1f}% (calls={res['gsm8k_en_calc']['mean_calc_calls']}, {res['gsm8k_en_calc']['lat_ms_bsz1']:.0f}ms) | "
        f"JA Calc={100*res['mgsm_ja_calc']['accuracy']:.1f}% (calls={res['mgsm_ja_calc']['mean_calc_calls']}, {res['mgsm_ja_calc']['lat_ms_bsz1']:.0f}ms)"
    )
    print(msg, flush=True)
    del turbo, peft_model, base
    torch.cuda.empty_cache()
    return res


def train_format_robust_router(
    ckpt_path: Path,
    model_id: str,
    core_start: int,
    core_end: int,
    train_items: list[dict],
    tokenizer,
    gsm_prompts: list[str],
    mgsm_prompts: list[str],
    seed: int,
    device: torch.device,
) -> dict:
    print(f"\n=== [Format-Robust Bilingual Router] Reloading {ckpt_path} ===", flush=True)
    # Assert zero overlap with PPL eval texts
    assert len(set(RAW_PROSE_EN_TRAIN) & set(GENERAL_EN_TEXTS)) == 0
    assert len(set(RAW_PROSE_JA_TRAIN) & set(GENERAL_JA_TEXTS)) == 0

    set_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, target_modules=TARGET_MODULES,
        layers_to_transform=list(range(core_start, core_end)),
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, lora_cfg)
    turbo = ZeroForgettingTurboLM(peft_model, core_start=core_start, core_end=core_end, preserve_manifold_norm=True, init_beta=0.5).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    turbo.load_state_dict(state, strict=False)
    turbo.eval()
    auto_turbo = AutoTurboLM(turbo, router_bottleneck=64).to(device).eval()

    rng = random.Random(seed * 313 + 9)
    pos_prompts = [format_chat_prompt(tokenizer, x["question"]) for x in rng.sample(train_items, 240)]
    neg_chat_en = [format_chat_prompt(tokenizer, q) for q in (GEN_EN_TRAIN + GEN_EN_HARD_NEG_TRAIN)]
    neg_chat_ja = [format_chat_prompt(tokenizer, q) for q in (GEN_JA_TRAIN + GEN_JA_HARD_NEG_TRAIN)]
    neg_prompts = neg_chat_en + neg_chat_ja + list(RAW_PROSE_EN_TRAIN) + list(RAW_PROSE_JA_TRAIN)

    X_pos = extract_h0_batch(auto_turbo, tokenizer, pos_prompts, device)
    X_neg = extract_h0_batch(auto_turbo, tokenizer, neg_prompts, device)
    X_tr = torch.cat([X_pos, X_neg], dim=0).to(device)
    y_tr = torch.cat([torch.ones(len(X_pos)), torch.zeros(len(X_neg))], dim=0).to(device)

    router_params = list(auto_turbo.entry_router.parameters())
    opt = torch.optim.AdamW(router_params, lr=3e-3, weight_decay=0.01)
    pos_weight = torch.tensor([0.5], device=device)

    auto_turbo.entry_router.train()
    for epoch in range(1, 201):
        opt.zero_grad(set_to_none=True)
        logits = auto_turbo.entry_router(X_tr)
        loss = F.binary_cross_entropy_with_logits(logits, y_tr, pos_weight=pos_weight)
        loss.backward()
        opt.step()
    auto_turbo.entry_router.eval()

    test_suites = {
        "gen_en_normal": [format_chat_prompt(tokenizer, q) for q in GEN_EN_TEST],
        "gen_en_hard_neg": [format_chat_prompt(tokenizer, q) for q in GEN_EN_HARD_NEG_TEST],
        "gen_ja_normal": [format_chat_prompt(tokenizer, q) for q in GEN_JA_TEST],
        "gen_ja_hard_neg": [format_chat_prompt(tokenizer, q) for q in GEN_JA_HARD_NEG_TEST],
        "ppl_en_texts": list(GENERAL_EN_TEXTS),
        "ppl_ja_texts": list(GENERAL_JA_TEXTS),
        "gsm8k_en_test": gsm_prompts,
        "mgsm_ja_test_zeroshot": mgsm_prompts,
    }
    routing_stats: dict[str, dict] = {}
    with torch.no_grad():
        for name, plist in test_suites.items():
            X = extract_h0_batch(auto_turbo, tokenizer, plist, device).to(device)
            probs = torch.sigmoid(auto_turbo.entry_router(X))
            on_cnt = int((probs >= 0.5).sum().item())
            tot = len(plist)
            routing_stats[name] = {
                "on": on_cnt,
                "total": tot,
                "on_rate": round(on_cnt / max(1, tot), 4),
                "mean_p": round(float(probs.mean().item()), 4),
            }
            print(f"  [robust_router] {name:24s}: ON={on_cnt:3d}/{tot:3d} ({100*on_cnt/tot:5.1f}%) mean_p={float(probs.mean()):.3f}", flush=True)

    del auto_turbo, turbo, peft_model, base
    torch.cuda.empty_cache()
    return {
        "router_params": sum(p.numel() for p in router_params),
        "train_pos_en_only": len(pos_prompts),
        "train_neg_chat_en": len(neg_chat_en),
        "train_neg_chat_ja": len(neg_chat_ja),
        "train_neg_raw_prose_en": len(RAW_PROSE_EN_TRAIN),
        "train_neg_raw_prose_ja": len(RAW_PROSE_JA_TRAIN),
        "routing": routing_stats,
    }


def compute_3seed_summary(data: dict) -> Optional[dict]:
    seeds = [42, 123, 456]
    c_keys = {42: "core_eq_short_t1_s42", 123: "core_eq_short_t1_s123", 456: "core_eq_short_t1_s456"}
    t_keys = {42: "turbo_t3_beta05_s42", 123: "turbo_t3_beta05_s123", 456: "turbo_t3_beta05_s456"}
    if not all(c_keys[s] in data["arms"] and t_keys[s] in data["arms"] for s in seeds):
        return None

    summary: dict = {"seeds": seeds, "metrics": {}, "mcnemar_pooled_750": {}}
    for field in ("gsm8k_en_raw", "gsm8k_en_calc", "mgsm_ja_raw", "mgsm_ja_calc"):
        c_accs = [data["arms"][c_keys[s]][field]["accuracy"] for s in seeds]
        t_accs = [data["arms"][t_keys[s]][field]["accuracy"] for s in seeds]
        c_toks = [data["arms"][c_keys[s]][field]["mean_tokens"] for s in seeds]
        t_toks = [data["arms"][t_keys[s]][field]["mean_tokens"] for s in seeds]
        summary["metrics"][field] = {
            "core_t1_acc_mean": round(statistics.mean(c_accs), 4),
            "core_t1_acc_std": round(statistics.stdev(c_accs), 4),
            "turbo_t3_acc_mean": round(statistics.mean(t_accs), 4),
            "turbo_t3_acc_std": round(statistics.stdev(t_accs), 4),
            "diff_pp": round(100.0 * (statistics.mean(t_accs) - statistics.mean(c_accs)), 2),
            "core_t1_tok_mean": round(statistics.mean(c_toks), 2),
            "turbo_t3_tok_mean": round(statistics.mean(t_toks), 2),
            "core_t1_per_seed": {str(s): round(data["arms"][c_keys[s]][field]["accuracy"], 4) for s in seeds},
            "turbo_t3_per_seed": {str(s): round(data["arms"][t_keys[s]][field]["accuracy"], 4) for s in seeds},
        }
        # Pooled paired McNemar across all 3 * 250 = 750 items
        b = 0  # turbo correct, core wrong
        c = 0  # core correct, turbo wrong
        for s in seeds:
            c_arr = data["arms"][c_keys[s]][field]["per_item_correct"]
            t_arr = data["arms"][t_keys[s]][field]["per_item_correct"]
            for ci, ti in zip(c_arr, t_arr):
                if ti == 1 and ci == 0:
                    b += 1
                elif ci == 1 and ti == 0:
                    c += 1
        summary["mcnemar_pooled_750"][field] = {
            "turbo_wins_b": b,
            "core_wins_c": c,
            "discordant_n": b + c,
            "p_value_two_sided": round(exact_mcnemar_pvalue(b, c), 6),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["phase1", "phase2", "all"], default="phase1")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=460)
    parser.add_argument("--micro_batch", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--n_eval", type=int, default=250)
    parser.add_argument("--n_latency", type=int, default=20)
    parser.add_argument("--m10_dir", type=str, default="runs/m10_gsm8k_mgsm_05b")
    parser.add_argument("--out_dir", type=str, default="runs/m11_rigor_and_calc")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.json"
    m10_dir = Path(args.m10_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.resume and res_path.exists():
        data = json.loads(res_path.read_text(encoding="utf-8"))
        print(f"Resuming {res_path}: saved arms={list(data.get('arms', {}).keys())}", flush=True)
    else:
        data = {"config": vars(args), "arms": {}}

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token_id = tokenizer.eos_token_id

    gsm_ds = load_dataset("openai/gsm8k", "main")
    mgsm_ja_test = load_dataset("juletxara/mgsm", "ja")["test"]
    train_items = []
    for ex in gsm_ds["train"]:
        eq_target = extract_equations_target(ex["answer"])
        gold = extract_gold_answer(ex["answer"])
        if eq_target is not None and gold is not None:
            train_items.append({"question": ex["question"], "eq_short": eq_target, "gold": gold})

    gsm_test = gsm_ds["test"].select(range(args.n_eval))
    mgsm_test = mgsm_ja_test.select(range(min(args.n_eval, len(mgsm_ja_test))))
    overlap = verify_disjoint_questions([x["question"] for x in train_items], [ex["question"] for ex in gsm_test])
    print(f"Milestone 11 ({args.stage}): model={args.model} train={len(train_items)} en_test={len(gsm_test)} ja_test={len(mgsm_test)} overlap={overlap}", flush=True)

    gsm_questions = [ex["question"] for ex in gsm_test]
    gsm_golds = [extract_gold_answer(ex["answer"]) or "" for ex in gsm_test]
    gsm_prompts = [format_chat_prompt(tokenizer, q) for q in gsm_questions]

    mgsm_questions = [ex["question"] for ex in mgsm_test]
    mgsm_golds = [str(ex["answer_number"]) for ex in mgsm_test]
    mgsm_prompts = [format_chat_prompt(tokenizer, q) for q in mgsm_questions]

    # Reference unmodified base stats
    set_seed(42)
    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()
    n_layers = base_model.config.num_hidden_layers
    core_start, core_end = n_layers // 3, (2 * n_layers + 1) // 3
    base_ppl_en = compute_general_ppl(lambda x, am: base_model(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_EN_TEXTS, device)
    base_ppl_ja = compute_general_ppl(lambda x, am: base_model(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_JA_TEXTS, device)
    probe_enc = tokenizer(GENERAL_JA_TEXTS[0], return_tensors="pt").to(device)
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            ref_probe_logits = base_model(**probe_enc, use_cache=False).logits.detach().clone()
    del base_model
    torch.cuda.empty_cache()

    data["config"].update({"core_start": core_start, "core_end": core_end, "base_ppl_en": base_ppl_en, "base_ppl_ja": base_ppl_ja, "overlap": overlap})
    save_json(res_path, data)

    # ---------- PHASE 1 ----------
    if args.stage in ("phase1", "all"):
        if "turbo_t2_beta07_s42" not in data["arms"]:
            data["arms"]["turbo_t2_beta07_s42"] = eval_saved_m10_turbo(
                "turbo_t2_beta07_s42", m10_dir / "turbo_eq_short_t2_beta07_trainable.pt",
                args.model, core_start, core_end, 2, 0.7, tokenizer,
                gsm_prompts, gsm_golds, gsm_questions, mgsm_prompts, mgsm_golds, mgsm_questions,
                args.n_latency, also_eval_raw=False, device=device,
            )
            save_json(res_path, data)

        if "turbo_t3_beta05_s42" not in data["arms"]:
            data["arms"]["turbo_t3_beta05_s42"] = eval_saved_m10_turbo(
                "turbo_t3_beta05_s42", m10_dir / "turbo_eq_short_t3_beta05_trainable.pt",
                args.model, core_start, core_end, 3, 0.5, tokenizer,
                gsm_prompts, gsm_golds, gsm_questions, mgsm_prompts, mgsm_golds, mgsm_questions,
                args.n_latency, also_eval_raw=True, device=device,
            )
            save_json(res_path, data)

        if "eq_short_lora_lr2e4_s42" not in data["arms"]:
            data["arms"]["eq_short_lora_lr2e4_s42"] = train_lora_control(
                "eq_short_lora_lr2e4_s42", args.model, train_items, tokenizer,
                gsm_prompts, gsm_golds, gsm_questions, mgsm_prompts, mgsm_golds, mgsm_questions,
                base_ppl_en, base_ppl_ja, core_only=False, core_start=core_start, core_end=core_end,
                lr=2e-4, steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
                seed=42, n_latency=args.n_latency, device=device,
            )
            save_json(res_path, data)

        if "core_eq_short_t1_s42" not in data["arms"]:
            data["arms"]["core_eq_short_t1_s42"] = train_lora_control(
                "core_eq_short_t1_s42", args.model, train_items, tokenizer,
                gsm_prompts, gsm_golds, gsm_questions, mgsm_prompts, mgsm_golds, mgsm_questions,
                base_ppl_en, base_ppl_ja, core_only=True, core_start=core_start, core_end=core_end,
                lr=2e-4, steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
                seed=42, n_latency=args.n_latency, device=device,
            )
            save_json(res_path, data)

        if "robust_router" not in data:
            data["robust_router"] = train_format_robust_router(
                m10_dir / "turbo_eq_short_t3_beta05_trainable.pt",
                args.model, core_start, core_end, train_items, tokenizer,
                gsm_prompts, mgsm_prompts, seed=42, device=device,
            )
            save_json(res_path, data)

    # ---------- PHASE 2 ----------
    if args.stage in ("phase2", "all"):
        for seed in (123, 456):
            ckey = f"core_eq_short_t1_s{seed}"
            if ckey not in data["arms"]:
                data["arms"][ckey] = train_lora_control(
                    ckey, args.model, train_items, tokenizer,
                    gsm_prompts, gsm_golds, gsm_questions, mgsm_prompts, mgsm_golds, mgsm_questions,
                    base_ppl_en, base_ppl_ja, core_only=True, core_start=core_start, core_end=core_end,
                    lr=2e-4, steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
                    seed=seed, n_latency=args.n_latency, device=device,
                )
                save_json(res_path, data)

            tkey = f"turbo_t3_beta05_s{seed}"
            if tkey not in data["arms"]:
                data["arms"][tkey] = train_turbo_t3_seed(
                    tkey, args.model, core_start, core_end, train_items, tokenizer,
                    gsm_prompts, gsm_golds, gsm_questions, mgsm_prompts, mgsm_golds, mgsm_questions,
                    base_ppl_en, base_ppl_ja, probe_enc, ref_probe_logits,
                    steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
                    seed=seed, n_latency=args.n_latency, out_dir=out_dir, device=device,
                )
                save_json(res_path, data)

        s3 = compute_3seed_summary(data)
        if s3 is not None:
            data["summary_3seed"] = s3
            save_json(res_path, data)
            print("\n=== 3-SEED SUMMARY (core_t1 vs turbo_t3) ===", flush=True)
            for k, v in s3["metrics"].items():
                mc = s3["mcnemar_pooled_750"][k]
                print(
                    f"  {k:16s}: CoreT1={100*v['core_t1_acc_mean']:.1f}±{100*v['core_t1_acc_std']:.1f}% | "
                    f"TurboT3={100*v['turbo_t3_acc_mean']:.1f}±{100*v['turbo_t3_acc_std']:.1f}% ({v['diff_pp']:+.2f}pp) | "
                    f"McNemar b={mc['turbo_wins_b']} c={mc['core_wins_c']} p={mc['p_value_two_sided']:.6f}",
                    flush=True,
                )

    print(f"\nSaved Milestone 11 results to {res_path}", flush=True)


if __name__ == "__main__":
    main()
