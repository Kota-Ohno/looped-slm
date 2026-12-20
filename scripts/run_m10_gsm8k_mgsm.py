"""Milestone 10: Real Public Dataset Benchmark (openai/gsm8k + zero-shot juletxara/mgsm ja).

Compares 5 parameter-matched (~18M trainable params) arms on Qwen/Qwen2.5-1.5B-Instruct
(28 layers, hidden_size=1536, Core layers[9..19]):
  1. base_zero_shot      : unmodified pretrained model (T=1)
  2. full_cot_lora       : All-28L LoRA r=16 on natural GSM8K CoT (markup stripped), merged for eval
  3. eq_short_lora       : All-28L LoRA r=16 on compact equation-only CoT (`eq1; eq2\\n#### ans`), merged
  4. turbo_eq_short_t2   : ZeroForgettingTurboLM (Core 9..19 LoRA r=32 + TurboLoopAdapter, T=2)
  5. turbo_eq_short_t3   : ZeroForgettingTurboLM (Core 9..19 LoRA r=32 + TurboLoopAdapter, T=3, deep sup)

Followed by a Bilingual Pass-0 `TurboEntryRouter` (trained strictly on English GSM8K train questions
+ EN/JA general & math-concept hard negatives; zero Japanese math word problems in router training!)
evaluated zero-shot on unseen MGSM-JA, GSM8K-EN test, and held-out EN/JA general & hard-negative sets.
"""

from __future__ import annotations

import argparse
import json
import math
import random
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
from looped_slm.tasks.gsm8k_utils import (
    classify_math_error,
    extract_equations_target,
    extract_gold_answer,
    extract_predicted_number,
    strip_calculator_markup,
    verify_disjoint_questions,
)
from looped_slm.trainer import set_seed
from looped_slm.turbo import ZeroForgettingTurboLM
from run_m2_turbo_vs_cot import GENERAL_EN_TEXTS, GENERAL_JA_TEXTS, compute_general_ppl

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# ---------- Router Negatives (strictly disjoint train vs test) ----------

GEN_EN_TRAIN = [
    "Explain how photosynthesis works in plants.",
    "Write a short email thanking a colleague for their help.",
    "Summarize the causes of the Industrial Revolution.",
    "What is the capital city of Australia?",
    "Give three tips for improving sleep quality.",
    "Translate 'good morning' into French and Spanish.",
    "List five healthy breakfast ideas for busy weekdays.",
    "Describe the water cycle in simple terms.",
    "Why is the sky blue during the daytime?",
    "Explain the difference between TCP and UDP.",
    "Write a haiku about autumn leaves falling.",
    "What are the main functions of an operating system?",
    "Recommend three classic science fiction novels.",
    "How do vaccines train the immune system?",
    "Briefly describe the life cycle of a butterfly.",
    "What is the difference between weather and climate?",
    "Explain what a hash table does in computer science.",
    "Draft a polite message declining a meeting invitation.",
    "How does a refrigerator keep food cold?",
    "What were the major achievements of the Renaissance?",
    "Compare renewable and non-renewable energy sources.",
    "Give an example of a metaphor in everyday English.",
    "Why do seasons change throughout the year?",
    "Explain how public-key cryptography works at a high level.",
    "List four common symptoms of dehydration.",
    "What is the role of mitochondria inside a cell?",
    "Write a concise product description for a ceramic mug.",
    "How did the printing press change European society?",
    "Name the planets in our solar system in order.",
    "Explain the difference between RAM and SSD storage.",
    "What makes jazz music distinct from classical music?",
    "Suggest a simple stretching routine for desk workers.",
    "How are volcanic islands typically formed?",
    "What does DNS stand for and why is it needed?",
    "Explain the concept of supply and demand without equations.",
    "Give tips for organizing a cluttered workspace.",
    "Who wrote Pride and Prejudice and when was it published?",
    "Describe how airplanes generate lift.",
    "What is the difference between active and passive voice?",
    "List steps to brew a good cup of pour-over coffee.",
    "How does MRI imaging work without X-rays?",
    "Explain what biodiversity means for an ecosystem.",
    "Write a short bio for a fictional landscape photographer.",
    "What are the benefits of regular aerobic exercise?",
    "Describe how glaciers shape mountain valleys.",
]

GEN_EN_HARD_NEG_TRAIN = [
    "What is the Pythagorean theorem?",
    "Define a prime number in plain English.",
    "Who is considered the father of algebra?",
    "Explain what standard deviation means conceptually.",
    "What is the difference between mean and median?",
    "Why is division by zero undefined?",
    "Explain the history of the number zero.",
    "What is a Fibonacci sequence in nature?",
    "Define what an irrational number is.",
    "What does probability measure in statistics?",
    "Explain the concept of a mathematical proof.",
    "What is the difference between a square and a rectangle?",
    "What does exponential growth mean in biology?",
    "Name three famous mathematicians from ancient Greece.",
    "What is the purpose of calculus in physics?",
]

GEN_EN_TEST = [
    "Explain how solar panels convert sunlight into electricity.",
    "Write a short thank-you note after a job interview.",
    "What caused the fall of the Roman Empire?",
    "What is the capital of Canada?",
    "Share three practical habits for learning a new language.",
    "Translate 'thank you very much' into German and Italian.",
    "Describe how clouds form in the atmosphere.",
    "Explain the difference between HTTP and HTTPS.",
    "Write a short poem about a quiet winter evening.",
    "What does a compiler do to source code?",
    "Suggest three good books about world history.",
    "How do antibiotics fight bacterial infections?",
    "Explain the greenhouse effect in simple language.",
    "Why do earthquakes happen along tectonic plate boundaries?",
    "What is the difference between a virus and a bacterium?",
    "Draft a friendly reminder about an upcoming deadline.",
    "How does a microwave oven heat food?",
    "Summarize the importance of the Silk Road.",
    "Give three ways to reduce household plastic waste.",
    "What is the function of red blood cells?",
    "Compare SQL and NoSQL databases briefly.",
    "Explain what irony means in literature.",
    "How do tides respond to the moon's gravity?",
    "What is a git branch used for in software development?",
    "Describe the basic structure of DNA.",
    "Why is biodiversity important for agriculture?",
    "Write a brief introduction for a cooking blog.",
    "How does Bluetooth connect nearby devices?",
    "Name the five oceans of the world.",
    "Explain the difference between hardware and software.",
]

GEN_EN_HARD_NEG_TEST = [
    "What is Euler's identity famous for?",
    "Define what a polygon is.",
    "Explain the meaning of correlation versus causation.",
    "What is a logarithmic scale used for?",
    "Who invented the Cartesian coordinate system?",
    "Describe what symmetry means in geometry.",
    "What is the difference between a permutation and a combination?",
    "Why are prime numbers useful in cybersecurity?",
    "Explain the concept of a limit in plain words.",
    "What is the golden ratio in art and architecture?",
]

GEN_JA_TRAIN = [
    "光合成の仕組みをわかりやすく説明してください。",
    "同僚への丁寧なお礼メールを短く書いてください。",
    "産業革命が社会に与えた影響を要約してください。",
    "オーストラリアの首都はどこですか？",
    "睡眠の質を高めるコツを3つ教えてください。",
    "「おはようございます」をフランス語とスペイン語に訳してください。",
    "忙しい朝におすすめの朝食メニューを5つ挙げてください。",
    "水循環の仕組みを中学生向けに説明してください。",
    "昼間の空が青く見える理由は何ですか？",
    "TCPとUDPの違いを簡潔に教えてください。",
    "秋の紅葉をテーマにした俳句を一句詠んでください。",
    "OSの主な役割は何ですか？",
    "おすすめのSF小説を3冊紹介してください。",
    "ワクチンは免疫システムにどのように働きますか？",
    "蝶が成虫になるまでの過程を説明してください。",
    "天気と気候の違いは何ですか？",
    "ハッシュテーブルとは何か簡単に説明してください。",
    "会議の招待を丁寧に断る文章を作成してください。",
    "冷蔵庫はどのようにして食品を冷やしていますか？",
    "ルネサンス期の特徴を簡単に教えてください。",
    "再生可能エネルギーと化石燃料の違いを比較してください。",
    "日本語における比喩の例を挙げてください。",
    "季節が変化する理由は何ですか？",
    "公開鍵暗号の概要をわかりやすく説明してください。",
    "脱水症状の主なサインを4つ教えてください。",
    "細胞内のミトコンドリアの役割は何ですか？",
    "陶器製マグカップの紹介文を短く書いてください。",
    "活版印刷の発明が社会をどう変えたか教えてください。",
    "太陽系の惑星を太陽に近い順に並べてください。",
    "メモリ（RAM）とSSDの違いを説明してください。",
    "ジャズとクラシック音楽の主な違いは何ですか？",
    "デスクワーク向けの簡単なストレッチを紹介してください。",
    "火山島はどのようにして形成されますか？",
    "DNSの役割を初心者向けに説明してください。",
    "需要と供給の関係を数式なしで説明してください。",
    "机の上をすっきり整理するコツを教えてください。",
    "『吾輩は猫である』の作者は誰ですか？",
    "飛行機が揚力を得て飛ぶ仕組みを説明してください。",
    "能動態と受動態の違いを教えてください。",
    "おいしいハンドドリップコーヒーを淹れる手順を挙げてください。",
    "MRIがX線を使わずに体内を撮影できる理由は何ですか？",
    "生態系における生物多様性の意味を説明してください。",
    "風景写真家の短いプロフィール文を書いてください。",
    "有酸素運動を続けるメリットは何ですか？",
    "氷河が山の谷をどのように削るか説明してください。",
]

GEN_JA_HARD_NEG_TRAIN = [
    "ピタゴラスの定理とは何ですか？",
    "素数の定義をわかりやすく説明してください。",
    "代数学の発展に貢献した歴史上の人物を教えてください。",
    "標準偏差が表す意味を言葉で説明してください。",
    "平均値と中央値の違いは何ですか？",
    "なぜゼロで割ることが定義されないのですか？",
    "数字のゼロが発見された歴史を簡単に教えてください。",
    "自然界に見られるフィボナッチ数列の例を挙げてください。",
    "無理数とはどのような数ですか？",
    "統計学における確率とは何を測る指標ですか？",
    "数学における証明の役割を説明してください。",
    "正方形と長方形の違いを言葉で教えてください。",
    "指数関数的な増加とはどういうイメージですか？",
    "古代ギリシャの有名な数学者を3人挙げてください。",
    "微分積分は物理学で何のために使われますか？",
]

GEN_JA_TEST = [
    "太陽光パネルが電気を生み出す仕組みを説明してください。",
    "面接後のお礼メールの例文を短く書いてください。",
    "ローマ帝国が衰退した主な要因は何ですか？",
    "カナダの首都はどこですか？",
    "外国語学習を継続するための習慣を3つ教えてください。",
    "「ありがとうございます」をドイツ語とイタリア語に訳してください。",
    "雲ができる仕組みを簡単に説明してください。",
    "HTTPとHTTPSの違いは何ですか？",
    "静かな冬の夜を描写した短い詩を書いてください。",
    "コンパイラはソースコードに対して何を行いますか？",
    "世界史が面白くなる入門書を3冊挙げてください。",
    "抗生物質は細菌に対してどのように働きますか？",
    "温室効果の仕組みをわかりやすく教えてください。",
    "プレート境界で地震が起きやすい理由は何ですか？",
    "ウイルスと細菌の主な違いは何ですか？",
    "締切が近いことを丁寧に知らせる連絡文を作ってください。",
    "電子レンジが食品を温める原理を説明してください。",
    "シルクロードが歴史上果たした役割を要約してください。",
    "家庭でプラスチックごみを減らす工夫を3つ挙げてください。",
    "赤血球の主な働きは何ですか？",
    "SQLとNoSQLデータベースの違いを簡潔に教えてください。",
    "文学における皮肉とはどういう表現ですか？",
    "月の引力と潮の満ち引きの関係を説明してください。",
    "Gitのブランチは何のために使いますか？",
    "DNAの基本構造をわかりやすく説明してください。",
    "農業において生物多様性が大切な理由は何ですか？",
    "料理ブログの冒頭のあいさつ文を書いてください。",
    "Bluetoothで機器同士がつながる仕組みを教えてください。",
    "地球上の主な海洋の名前を挙げてください。",
    "ハードウェアとソフトウェアの違いを説明してください。",
]

GEN_JA_HARD_NEG_TEST = [
    "オイラーの等式はなぜ有名なのですか？",
    "多角形とは何か言葉で定義してください。",
    "相関関係と因果関係の違いを説明してください。",
    "対数目盛はどのような場面で使われますか？",
    "直交座標系を考案した人物は誰ですか？",
    "幾何学における対称性の意味を教えてください。",
    "順列と組み合わせの違いを言葉で説明してください。",
    "素数が暗号技術で重要な理由は何ですか？",
    "数学の極限という考え方を日常の例で説明してください。",
    "美術や建築における黄金比とは何ですか？",
]


def format_chat_prompt(tokenizer, user_text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def encode_sft_microbatch(
    items: list[dict],
    target_key: str,
    tokenizer,
    eos_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode right-padded SFT batch with prompt tokens masked to -100."""
    seqs: list[list[int]] = []
    lbls: list[list[int]] = []
    for item in items:
        prompt_str = format_chat_prompt(tokenizer, item["question"])
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        target_ids = tokenizer.encode(item[target_key], add_special_tokens=False)
        full_ids = prompt_ids + target_ids + [eos_id]
        full_lbl = [-100] * len(prompt_ids) + target_ids + [eos_id]
        seqs.append(full_ids)
        lbls.append(full_lbl)

    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, max_len), eos_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, lbls)):
        n = len(s)
        input_ids[i, :n] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(l, dtype=torch.long)
    return input_ids, attn_mask, labels


def shifted_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )


def get_lr(step: int, max_steps: int, base_lr: float, warmup_steps: int = 50, min_lr: float = 1e-5) -> float:
    if step <= warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def count_trainable_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def summarize_predictions(records: list[dict], lat_subset_ms: list[float]) -> dict:
    n = len(records)
    err_counts = Counter(r["error_type"] for r in records)
    n_correct = err_counts.get("correct", 0)
    mean_tokens = sum(r["n_tokens"] for r in records) / max(1, n)
    sample_correct = [r for r in records if r["error_type"] == "correct"][:5]
    sample_wrong = [r for r in records if r["error_type"] != "correct"][:5]
    return {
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
        "sample_correct": sample_correct,
        "sample_wrong": sample_wrong,
    }


@torch.no_grad()
def eval_standard_dataset(
    model,
    tokenizer,
    prompts: list[str],
    golds: list[str],
    questions: list[str],
    device: torch.device,
    max_new_tokens: int,
    eval_bsz: int = 16,
    n_latency: int = 20,
) -> dict:
    model.eval()
    eos_id = tokenizer.eos_token_id
    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    tokenizer.pad_token_id = eos_id

    records: list[dict] = []
    for i in range(0, len(prompts), eval_bsz):
        bp = prompts[i : i + eval_bsz]
        enc = tokenizer(bp, padding=True, return_tensors="pt").to(device)
        in_len = enc["input_ids"].size(1)
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=eos_id,
            eos_token_id=eos_id,
        )
        for j in range(len(bp)):
            gen = out[j, in_len:]
            eos_pos = (gen == eos_id).nonzero(as_tuple=False)
            if len(eos_pos) > 0:
                n_toks = int(eos_pos[0].item()) + 1
                gen_slice = gen[:n_toks]
                hit_max = False
            else:
                n_toks = int(gen.numel())
                gen_slice = gen
                hit_max = n_toks >= max_new_tokens
            txt = tokenizer.decode(gen_slice, skip_special_tokens=True)
            pred_num = extract_predicted_number(txt)
            gold = golds[i + j]
            err = classify_math_error(txt, pred_num, gold, hit_max)
            records.append(
                {
                    "idx": i + j,
                    "question": questions[i + j],
                    "gold": gold,
                    "pred": pred_num,
                    "n_tokens": n_toks,
                    "hit_max_tokens": hit_max,
                    "error_type": err,
                    "output": txt[:500],
                }
            )

    # Fair bsz=1 wall-clock timing on the exact first n_latency items
    lat_ms: list[float] = []
    warmup_n = min(3, len(prompts))
    for k in range(warmup_n):
        enc1 = tokenizer(prompts[k], return_tensors="pt").to(device)
        _ = model.generate(**enc1, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=eos_id, eos_token_id=eos_id)
    if device.type == "cuda":
        torch.cuda.synchronize()
    for k in range(min(n_latency, len(prompts))):
        enc1 = tokenizer(prompts[k], return_tensors="pt").to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model.generate(**enc1, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=eos_id, eos_token_id=eos_id)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    tokenizer.padding_side = orig_pad_side
    return summarize_predictions(records, lat_ms)


@torch.no_grad()
def eval_turbo_dataset(
    turbo: ZeroForgettingTurboLM,
    tokenizer,
    prompts: list[str],
    golds: list[str],
    questions: list[str],
    device: torch.device,
    num_loops: int,
    max_new_tokens: int,
    n_latency: int = 20,
) -> dict:
    turbo.eval()
    eos_id = tokenizer.eos_token_id
    # Warmup fast merged-core KV-cache path
    for k in range(min(3, len(prompts))):
        ids = tokenizer.encode(prompts[k], add_special_tokens=False, return_tensors="pt").to(device)
        _ = turbo.generate_warp(ids, eos_token_id=eos_id, num_loops=num_loops, max_new_tokens=min(16, max_new_tokens), use_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    records: list[dict] = []
    lat_ms: list[float] = []
    all_lat_ms: list[float] = []
    for i, prompt in enumerate(prompts):
        ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt").to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids, n_toks = turbo.generate_warp(
            ids, eos_token_id=eos_id, num_loops=num_loops, max_new_tokens=max_new_tokens, use_cache=True
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        all_lat_ms.append(elapsed_ms)
        if i < n_latency:
            lat_ms.append(elapsed_ms)

        hit_max = (eos_id not in gen_ids) and (n_toks >= max_new_tokens)
        txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
        pred_num = extract_predicted_number(txt)
        gold = golds[i]
        err = classify_math_error(txt, pred_num, gold, hit_max)
        records.append(
            {
                "idx": i,
                "question": questions[i],
                "gold": gold,
                "pred": pred_num,
                "n_tokens": n_toks,
                "hit_max_tokens": hit_max,
                "error_type": err,
                "output": txt[:500],
            }
        )
        if (i + 1) % 50 == 0 or (i + 1) == len(prompts):
            cur_acc = sum(1 for r in records if r["error_type"] == "correct") / len(records)
            print(f"    eval turbo T={num_loops}: {i+1:3d}/{len(prompts)} acc={cur_acc:.3f} avg_ms={sum(all_lat_ms)/len(all_lat_ms):.0f}", flush=True)

    summary = summarize_predictions(records, lat_ms)
    summary["lat_ms_all"] = round(sum(all_lat_ms) / max(1, len(all_lat_ms)), 1)
    return summary


def save_progress(out_dir: Path, config: dict, arms: dict, router_res: Optional[dict] = None) -> None:
    payload = {"config": config, "arms": arms}
    if router_res is not None:
        payload["router"] = router_res
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def train_and_eval_lora_arm(
    arm_name: str,
    model_id: str,
    train_items: list[dict],
    target_key: str,
    tokenizer,
    gsm_prompts: list[str],
    gsm_golds: list[str],
    gsm_questions: list[str],
    mgsm_prompts: list[str],
    mgsm_golds: list[str],
    mgsm_questions: list[str],
    base_ppl_en: float,
    base_ppl_ja: float,
    steps: int,
    micro_batch: int,
    grad_accum: int,
    lr: float,
    max_new_tokens: int,
    n_latency: int,
    seed: int,
    device: torch.device,
) -> dict:
    print(f"\n=== [{arm_name}] Training (target={target_key}, steps={steps}) ===", flush=True)
    set_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=TARGET_MODULES,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, lora_cfg).to(device)
    n_trainable = count_trainable_params(peft_model)
    print(f"  [{arm_name}] trainable params = {n_trainable:,}", flush=True)

    params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warmup_steps = min(40, max(10, steps // 10))
    rng = random.Random(seed * 101 + 17)
    eos_id = tokenizer.eos_token_id
    t0 = time.perf_counter()

    loss_history: list[float] = []
    for step in range(1, steps + 1):
        peft_model.train()
        cur_lr = get_lr(step, steps, lr, warmup_steps=warmup_steps, min_lr=1e-5)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch_items = [train_items[rng.randrange(len(train_items))] for _ in range(micro_batch)]
            x, am, lbl = encode_sft_microbatch(batch_items, target_key, tokenizer, eos_id)
            x, am, lbl = x.to(device), am.to(device), lbl.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = peft_model(input_ids=x, attention_mask=am, use_cache=False).logits
                loss = shifted_ce(logits, lbl) / grad_accum
            loss.backward()
            step_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        loss_history.append(step_loss)
        if step % 100 == 0 or step == steps:
            avg_l = sum(loss_history[-50:]) / len(loss_history[-50:])
            print(f"  [{arm_name}] step {step:4d}/{steps} lr={cur_lr:.2e} loss={avg_l:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    train_s = round(time.perf_counter() - t0, 1)
    print(f"  [{arm_name}] Merging LoRA for fair inference...", flush=True)
    merged = peft_model.merge_and_unload().eval()
    del peft_model

    ppl_en = compute_general_ppl(lambda x, am: merged(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_EN_TEXTS, device)
    ppl_ja = compute_general_ppl(lambda x, am: merged(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_JA_TEXTS, device)
    res_en = eval_standard_dataset(merged, tokenizer, gsm_prompts, gsm_golds, gsm_questions, device, max_new_tokens=max_new_tokens, n_latency=n_latency)
    res_ja = eval_standard_dataset(merged, tokenizer, mgsm_prompts, mgsm_golds, mgsm_questions, device, max_new_tokens=max_new_tokens, n_latency=n_latency)
    print(
        f"--> [{arm_name}] PPL_EN={ppl_en:.4f} ({ppl_en-base_ppl_en:+.4f}) PPL_JA={ppl_ja:.4f} ({ppl_ja-base_ppl_ja:+.4f}) | "
        f"GSM8K={100*res_en['accuracy']:.1f}% ({res_en['mean_tokens']:.1f}tok, {res_en['lat_ms_bsz1']:.0f}ms) | "
        f"MGSM-JA={100*res_ja['accuracy']:.1f}% ({res_ja['mean_tokens']:.1f}tok, {res_ja['lat_ms_bsz1']:.0f}ms)",
        flush=True,
    )

    del merged, base
    torch.cuda.empty_cache()
    return {
        "arm": arm_name,
        "trainable_params": n_trainable,
        "train_seconds": train_s,
        "final_loss": round(sum(loss_history[-50:]) / len(loss_history[-50:]), 5),
        "ppl_en": ppl_en,
        "ppl_en_delta": round(ppl_en - base_ppl_en, 4),
        "ppl_ja": ppl_ja,
        "ppl_ja_delta": round(ppl_ja - base_ppl_ja, 4),
        "gsm8k_en": res_en,
        "mgsm_ja": res_ja,
    }


def train_and_eval_turbo_arm(
    arm_name: str,
    model_id: str,
    core_start: int,
    core_end: int,
    num_loops: int,
    train_items: list[dict],
    target_key: str,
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
    lr: float,
    adapter_lr: float,
    max_new_tokens: int,
    n_latency: int,
    seed: int,
    out_dir: Path,
    device: torch.device,
    init_beta: float = 0.15,
    gate_lr: Optional[float] = None,
) -> dict:
    print(
        f"\n=== [{arm_name}] Training (Core {core_start}..{core_end}, T={num_loops}, steps={steps}, "
        f"init_beta={init_beta}, lr={lr}, adapter_lr={adapter_lr}, gate_lr={gate_lr}) ===",
        flush=True,
    )
    set_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=TARGET_MODULES,
        layers_to_transform=list(range(core_start, core_end)),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, lora_cfg)
    turbo = ZeroForgettingTurboLM(
        peft_model, core_start=core_start, core_end=core_end,
        preserve_manifold_norm=True, init_beta=init_beta,
    ).to(device)
    n_trainable = count_trainable_params(turbo)
    print(f"  [{arm_name}] trainable params = {n_trainable:,}", flush=True)

    lora_params = [p for n, p in turbo.named_parameters() if p.requires_grad and not n.startswith("turbo_adapter.")]
    if gate_lr is not None:
        gate_names = {"turbo_adapter.alpha", "turbo_adapter.beta"}
        gate_params = [p for n, p in turbo.named_parameters() if p.requires_grad and n in gate_names]
        adapter_proj_params = [
            p for n, p in turbo.named_parameters()
            if p.requires_grad and n.startswith("turbo_adapter.") and n not in gate_names
        ]
        params = lora_params + adapter_proj_params + gate_params
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": lr},
                {"params": adapter_proj_params, "lr": adapter_lr},
                {"params": gate_params, "lr": gate_lr},
            ],
            weight_decay=0.01,
        )
    else:
        adapter_params = [p for n, p in turbo.named_parameters() if p.requires_grad and n.startswith("turbo_adapter.")]
        params = lora_params + adapter_params
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": lr},
                {"params": adapter_params, "lr": adapter_lr},
            ],
            weight_decay=0.01,
        )
    warmup_steps = min(40, max(10, steps // 10))
    rng = random.Random(seed * 101 + 17)
    eos_id = tokenizer.eos_token_id
    t0 = time.perf_counter()

    loss_history: list[float] = []
    for step in range(1, steps + 1):
        turbo.train()
        cur_lr = get_lr(step, steps, lr, warmup_steps=warmup_steps, min_lr=1e-5)
        cur_adapter_lr = get_lr(step, steps, adapter_lr, warmup_steps=warmup_steps, min_lr=adapter_lr * 0.05)
        opt.param_groups[0]["lr"] = cur_lr
        opt.param_groups[1]["lr"] = cur_adapter_lr
        if gate_lr is not None:
            cur_gate_lr = get_lr(step, steps, gate_lr, warmup_steps=warmup_steps, min_lr=gate_lr * 0.1)
            opt.param_groups[2]["lr"] = cur_gate_lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch_items = [train_items[rng.randrange(len(train_items))] for _ in range(micro_batch)]
            x, am, lbl = encode_sft_microbatch(batch_items, target_key, tokenizer, eos_id)
            x, am, lbl = x.to(device), am.to(device), lbl.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if num_loops == 2:
                    out = turbo(x, attention_mask=am, num_loops=2, return_all_steps=False)
                    loss = shifted_ce(out["logits"], lbl) / grad_accum
                else:
                    out = turbo(x, attention_mask=am, num_loops=num_loops, return_all_steps=True)
                    loss_final = shifted_ce(out["all_logits"][num_loops - 1], lbl)
                    loss_inter = sum(shifted_ce(out["all_logits"][t], lbl) for t in range(1, num_loops - 1)) / (num_loops - 2)
                    loss = (0.7 * loss_final + 0.3 * loss_inter) / grad_accum
            loss.backward()
            step_loss += float(loss.item())
            del out, loss
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        loss_history.append(step_loss)
        if step % 25 == 0 and device.type == "cuda":
            torch.cuda.empty_cache()
        if step % 100 == 0 or step == steps:
            avg_l = sum(loss_history[-50:]) / len(loss_history[-50:])
            print(f"  [{arm_name}] step {step:4d}/{steps} lr={cur_lr:.2e} loss={avg_l:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    train_s = round(time.perf_counter() - t0, 1)
    turbo.eval()

    with torch.no_grad():
        ta = turbo.turbo_adapter
        learned_tanh_abs_alpha = round(float(ta.alpha.float().tanh().abs().mean().item()), 4)
        learned_tanh_beta = round(float(ta.beta.float().tanh().mean().item()), 4)
    print(f"  [{arm_name}] learned tanh(|alpha|)={learned_tanh_abs_alpha:.4f} tanh(beta)={learned_tanh_beta:.4f}", flush=True)

    # Exact Zero-Forgetting check at T=1 (Turbo OFF)
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            post_t1 = turbo(probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], num_loops=1)["logits"]
        t1_diff = float((ref_probe_logits.float() - post_t1.float()).abs().max().item())
    ppl_en = compute_general_ppl(lambda x, am: turbo(x, attention_mask=am, num_loops=1)["logits"], tokenizer, GENERAL_EN_TEXTS, device)
    ppl_ja = compute_general_ppl(lambda x, am: turbo(x, attention_mask=am, num_loops=1)["logits"], tokenizer, GENERAL_JA_TEXTS, device)
    print(f"  [{arm_name}] T=1 max_logit_diff={t1_diff:.6f} | PPL_EN={ppl_en:.4f} ({ppl_en-base_ppl_en:+.4f}) PPL_JA={ppl_ja:.4f} ({ppl_ja-base_ppl_ja:+.4f})", flush=True)

    # Save trainable state dict so winner can be reloaded for Bilingual Router
    trainable_state = {k: v.detach().cpu() for k, v in turbo.state_dict().items() if "lora_" in k or k.startswith("turbo_adapter.")}
    ckpt_path = out_dir / f"{arm_name}_trainable.pt"
    torch.save(trainable_state, ckpt_path)

    # Enable Fast Merged-Core KV-cache inference
    turbo.enable_fast_inference()
    res_en = eval_turbo_dataset(turbo, tokenizer, gsm_prompts, gsm_golds, gsm_questions, device, num_loops=num_loops, max_new_tokens=max_new_tokens, n_latency=n_latency)
    res_ja = eval_turbo_dataset(turbo, tokenizer, mgsm_prompts, mgsm_golds, mgsm_questions, device, num_loops=num_loops, max_new_tokens=max_new_tokens, n_latency=n_latency)
    print(
        f"--> [{arm_name}] GSM8K={100*res_en['accuracy']:.1f}% ({res_en['mean_tokens']:.1f}tok, {res_en['lat_ms_bsz1']:.0f}ms) | "
        f"MGSM-JA={100*res_ja['accuracy']:.1f}% ({res_ja['mean_tokens']:.1f}tok, {res_ja['lat_ms_bsz1']:.0f}ms)",
        flush=True,
    )

    del turbo, peft_model, base
    torch.cuda.empty_cache()
    return {
        "arm": arm_name,
        "num_loops": num_loops,
        "init_beta": init_beta,
        "lr": lr,
        "adapter_lr": adapter_lr,
        "gate_lr": gate_lr,
        "learned_tanh_abs_alpha": learned_tanh_abs_alpha,
        "learned_tanh_beta": learned_tanh_beta,
        "trainable_params": n_trainable,
        "train_seconds": train_s,
        "final_loss": round(sum(loss_history[-50:]) / len(loss_history[-50:]), 5),
        "post_train_t1_max_logit_diff": t1_diff,
        "ppl_en": ppl_en,
        "ppl_en_delta": round(ppl_en - base_ppl_en, 4),
        "ppl_ja": ppl_ja,
        "ppl_ja_delta": round(ppl_ja - base_ppl_ja, 4),
        "checkpoint": str(ckpt_path),
        "gsm8k_en": res_en,
        "mgsm_ja": res_ja,
    }


@torch.no_grad()
def extract_h0_batch(auto_turbo: AutoTurboLM, tokenizer, prompts: list[str], device: torch.device) -> torch.Tensor:
    feats = []
    for p in prompts:
        ids = tokenizer.encode(p, add_special_tokens=False, return_tensors="pt").to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h0_q, *_ = auto_turbo.extract_pass0_state(ids)
        feats.append(h0_q.float().cpu())
    return torch.cat(feats, dim=0)


def train_and_eval_bilingual_router(
    best_arm: dict,
    model_id: str,
    core_start: int,
    core_end: int,
    train_items: list[dict],
    tokenizer,
    gsm_prompts: list[str],
    mgsm_prompts: list[str],
    probe_enc: dict[str, torch.Tensor],
    ref_probe_logits: torch.Tensor,
    n_latency: int,
    seed: int,
    device: torch.device,
) -> dict:
    num_loops = int(best_arm["num_loops"])
    print(f"\n=== [Bilingual Pass-0 Router] Reloading {best_arm['arm']} (T={num_loops}) ===", flush=True)
    set_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=TARGET_MODULES,
        layers_to_transform=list(range(core_start, core_end)),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, lora_cfg)
    turbo = ZeroForgettingTurboLM(
        peft_model, core_start=core_start, core_end=core_end,
        preserve_manifold_norm=True, init_beta=best_arm.get("init_beta", 0.15),
    ).to(device)
    state = torch.load(best_arm["checkpoint"], map_location=device, weights_only=True)
    turbo.load_state_dict(state, strict=False)
    turbo.eval()
    auto_turbo = AutoTurboLM(turbo, router_bottleneck=64).to(device)
    auto_turbo.eval()

    # Router training data: 240 EN GSM8K train questions ONLY (zero JA math!), 60 EN + 60 JA negs
    rng = random.Random(seed * 313 + 9)
    pos_train_items = rng.sample(train_items, 240)
    pos_train_prompts = [format_chat_prompt(tokenizer, x["question"]) for x in pos_train_items]
    neg_en_train_prompts = [format_chat_prompt(tokenizer, q) for q in (GEN_EN_TRAIN + GEN_EN_HARD_NEG_TRAIN)]
    neg_ja_train_prompts = [format_chat_prompt(tokenizer, q) for q in (GEN_JA_TRAIN + GEN_JA_HARD_NEG_TRAIN)]

    X_pos = extract_h0_batch(auto_turbo, tokenizer, pos_train_prompts, device)
    X_neg = extract_h0_batch(auto_turbo, tokenizer, neg_en_train_prompts + neg_ja_train_prompts, device)
    X_tr = torch.cat([X_pos, X_neg], dim=0).to(device)
    y_tr = torch.cat([torch.ones(len(X_pos)), torch.zeros(len(X_neg))], dim=0).to(device)

    router_params = list(auto_turbo.entry_router.parameters())
    n_router_params = sum(p.numel() for p in router_params)
    opt = torch.optim.AdamW(router_params, lr=3e-3, weight_decay=0.01)
    pos_weight = torch.tensor([0.5], device=device)

    auto_turbo.entry_router.train()
    for epoch in range(1, 201):
        opt.zero_grad(set_to_none=True)
        logits = auto_turbo.entry_router(X_tr)
        loss = F.binary_cross_entropy_with_logits(logits, y_tr, pos_weight=pos_weight)
        loss.backward()
        opt.step()
        if epoch % 50 == 0 or epoch == 200:
            print(f"  [router] epoch {epoch:3d}/200 loss={float(loss.item()):.5f}", flush=True)
    auto_turbo.entry_router.eval()

    # Disjoint test suites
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
                "min_p": round(float(probs.min().item()), 4),
                "max_p": round(float(probs.max().item()), 4),
            }
            print(f"  [router] {name:24s}: ON={on_cnt:3d}/{tot:3d} ({100*on_cnt/tot:5.1f}%) mean_p={float(probs.mean()):.3f}", flush=True)

    # Verify exact Auto-OFF bitwise match on probe_enc
    turbo.enable_fast_inference()
    eos_id = tokenizer.eos_token_id
    with torch.no_grad():
        # Verify Auto-OFF on probe_enc using uncached path / generate_auto_warp
        probe_res = auto_turbo.generate_auto_warp(
            probe_enc["input_ids"], eos_token_id=eos_id, num_loops=num_loops,
            max_new_tokens_on=128, max_new_tokens_off=1, router_thresh=0.5, use_cache=False,
        )
        auto_off_diff = float((ref_probe_logits[:, -1, :].float() - probe_res["first_logits"].float()).abs().max().item())

    # End-to-end bsz=1 latency via generate_auto_warp
    def time_auto_warp(plist: list[str], max_off: int = 32, max_on: int = 128) -> dict:
        n_t = min(n_latency, len(plist))
        for k in range(min(3, len(plist))):
            ids = tokenizer.encode(plist[k], add_special_tokens=False, return_tensors="pt").to(device)
            _ = auto_turbo.generate_auto_warp(ids, eos_id, num_loops=num_loops, max_new_tokens_on=min(16, max_on), max_new_tokens_off=min(16, max_off), use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lats, toks, acts = [], [], 0
        for k in range(n_t):
            ids = tokenizer.encode(plist[k], add_special_tokens=False, return_tensors="pt").to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = auto_turbo.generate_auto_warp(ids, eos_id, num_loops=num_loops, max_new_tokens_on=max_on, max_new_tokens_off=max_off, use_cache=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
            toks.append(out["n_tokens"])
            acts += int(out["turbo_activated"])
        return {
            "n": n_t,
            "turbo_on": acts,
            "mean_tokens": round(sum(toks) / max(1, len(toks)), 2),
            "lat_ms_bsz1": round(sum(lats) / max(1, len(lats)), 1),
        }

    e2e_latency = {
        "gen_en_auto_off": time_auto_warp(test_suites["gen_en_normal"], max_off=32, max_on=128),
        "gen_ja_auto_off": time_auto_warp(test_suites["gen_ja_normal"], max_off=32, max_on=128),
        "gsm8k_en_auto_on": time_auto_warp(gsm_prompts, max_off=32, max_on=128),
        "mgsm_ja_auto_on": time_auto_warp(mgsm_prompts, max_off=32, max_on=128),
    }

    del auto_turbo, turbo, peft_model, base
    torch.cuda.empty_cache()
    return {
        "attached_arm": best_arm["arm"],
        "router_params": n_router_params,
        "train_positives_en_only": len(pos_train_prompts),
        "train_negatives_en": len(neg_en_train_prompts),
        "train_negatives_ja": len(neg_ja_train_prompts),
        "auto_off_probe_activated": probe_res["turbo_activated"],
        "auto_off_max_logit_diff": auto_off_diff,
        "routing": routing_stats,
        "e2e_latency": e2e_latency,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=460)
    parser.add_argument("--micro_batch", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--adapter_lr", type=float, default=3e-4)
    parser.add_argument("--n_eval", type=int, default=250)
    parser.add_argument("--n_latency", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="runs/m10_gsm8k_mgsm_05b")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Milestone 10: model={args.model} device={device} steps={args.steps} n_eval={args.n_eval} seed={args.seed}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    eos_id = tokenizer.eos_token_id
    tokenizer.pad_token_id = eos_id

    # 1. Load & verify datasets (0-leakage)
    gsm_ds = load_dataset("openai/gsm8k", "main")
    mgsm_ja_test = load_dataset("juletxara/mgsm", "ja")["test"]

    train_items: list[dict] = []
    for ex in gsm_ds["train"]:
        eq_target = extract_equations_target(ex["answer"])
        gold = extract_gold_answer(ex["answer"])
        if eq_target is not None and gold is not None:
            train_items.append(
                {
                    "question": ex["question"],
                    "full_cot": strip_calculator_markup(ex["answer"]),
                    "eq_short": eq_target,
                    "gold": gold,
                }
            )
    gsm_test = gsm_ds["test"].select(range(args.n_eval))
    mgsm_test = mgsm_ja_test.select(range(min(args.n_eval, len(mgsm_ja_test))))

    overlap = verify_disjoint_questions(
        [x["question"] for x in train_items],
        [ex["question"] for ex in gsm_test],
    )
    print(f"Data ready: gsm8k_train_eq={len(train_items)}, gsm8k_test={len(gsm_test)}, mgsm_ja_test={len(mgsm_test)}, overlap={overlap}", flush=True)

    # Pure language-neutral prompts for all fine-tuned arms & router
    gsm_questions = [ex["question"] for ex in gsm_test]
    gsm_golds = [extract_gold_answer(ex["answer"]) or "" for ex in gsm_test]
    gsm_prompts = [format_chat_prompt(tokenizer, q) for q in gsm_questions]

    mgsm_questions = [ex["question"] for ex in mgsm_test]
    mgsm_golds = [str(ex["answer_number"]) for ex in mgsm_test]
    mgsm_prompts = [format_chat_prompt(tokenizer, q) for q in mgsm_questions]

    # Prompted format for unmodified zero-shot baseline
    base_gsm_prompts = [format_chat_prompt(tokenizer, q + "\nSolve step by step and end with '#### <number>'.") for q in gsm_questions]
    base_mgsm_prompts = [format_chat_prompt(tokenizer, q + "\n途中計算を書いて、最後に「#### 数値」の形式で答えを書いてください。") for q in mgsm_questions]

    # Load existing results when --resume is passed
    existing_arms: dict[str, dict] = {}
    res_path = out_dir / "results.json"
    if args.resume and res_path.exists():
        saved = json.loads(res_path.read_text(encoding="utf-8"))
        existing_arms = saved.get("arms", {})
        print(f"Resuming from {res_path}: found saved arms {list(existing_arms.keys())}", flush=True)

    # 2. Reference base PPL & probe logits (always computed once cleanly)
    print("\n=== [base_zero_shot] Loading unmodified pretrained model for reference ===", flush=True)
    set_seed(args.seed)
    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()
    n_layers = base_model.config.num_hidden_layers
    core_start = n_layers // 3
    core_end = (2 * n_layers + 1) // 3
    if args.model.endswith("1.5B-Instruct") and n_layers == 28:
        core_start, core_end = 9, 19
    print(f"Architecture: n_layers={n_layers}, hidden_size={base_model.config.hidden_size}, Core=[{core_start}..{core_end})", flush=True)

    base_ppl_en = compute_general_ppl(lambda x, am: base_model(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_EN_TEXTS, device)
    base_ppl_ja = compute_general_ppl(lambda x, am: base_model(input_ids=x, attention_mask=am, use_cache=False).logits, tokenizer, GENERAL_JA_TEXTS, device)

    probe_enc = tokenizer(GENERAL_JA_TEXTS[0], return_tensors="pt").to(device)
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            ref_probe_logits = base_model(**probe_enc, use_cache=False).logits.detach().clone()

    config = {
        "model": args.model,
        "n_layers": n_layers,
        "core_start": core_start,
        "core_end": core_end,
        "steps": args.steps,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "effective_batch": args.micro_batch * args.grad_accum,
        "lr": args.lr,
        "adapter_lr": args.adapter_lr,
        "seed": args.seed,
        "gsm8k_train_eq_count": len(train_items),
        "gsm8k_test_count": len(gsm_test),
        "mgsm_ja_test_count": len(mgsm_test),
        "train_test_overlap": overlap,
        "n_latency": args.n_latency,
    }
    arms: dict[str, dict] = dict(existing_arms)

    if "base_zero_shot" not in arms:
        base_en = eval_standard_dataset(base_model, tokenizer, base_gsm_prompts, gsm_golds, gsm_questions, device, max_new_tokens=384, n_latency=args.n_latency)
        base_ja = eval_standard_dataset(base_model, tokenizer, base_mgsm_prompts, mgsm_golds, mgsm_questions, device, max_new_tokens=384, n_latency=args.n_latency)
        print(
            f"--> [base_zero_shot] PPL_EN={base_ppl_en:.4f} PPL_JA={base_ppl_ja:.4f} | "
            f"GSM8K={100*base_en['accuracy']:.1f}% ({base_en['mean_tokens']:.1f}tok, {base_en['lat_ms_bsz1']:.0f}ms) | "
            f"MGSM-JA={100*base_ja['accuracy']:.1f}% ({base_ja['mean_tokens']:.1f}tok, {base_ja['lat_ms_bsz1']:.0f}ms)",
            flush=True,
        )
        arms["base_zero_shot"] = {
            "arm": "base_zero_shot",
            "trainable_params": 0,
            "train_seconds": 0.0,
            "ppl_en": base_ppl_en,
            "ppl_en_delta": 0.0,
            "ppl_ja": base_ppl_ja,
            "ppl_ja_delta": 0.0,
            "gsm8k_en": base_en,
            "mgsm_ja": base_ja,
        }
        save_progress(out_dir, config, arms)
    else:
        print(f"  Skipping saved arm: base_zero_shot (PPL_EN={base_ppl_en:.4f}, PPL_JA={base_ppl_ja:.4f})", flush=True)

    del base_model
    torch.cuda.empty_cache()

    # 3. Arm 2: full_cot_lora
    if "full_cot_lora" not in arms:
        arms["full_cot_lora"] = train_and_eval_lora_arm(
            "full_cot_lora", args.model, train_items, "full_cot", tokenizer,
            gsm_prompts, gsm_golds, gsm_questions, mgsm_prompts, mgsm_golds, mgsm_questions,
            base_ppl_en, base_ppl_ja, args.steps, args.micro_batch, args.grad_accum, args.lr,
            max_new_tokens=256, n_latency=args.n_latency, seed=args.seed, device=device,
        )
        save_progress(out_dir, config, arms)
    else:
        print("  Skipping saved arm: full_cot_lora", flush=True)

    # 4. Arm 3: eq_short_lora
    if "eq_short_lora" not in arms:
        arms["eq_short_lora"] = train_and_eval_lora_arm(
            "eq_short_lora", args.model, train_items, "eq_short", tokenizer,
            gsm_prompts, gsm_golds, gsm_questions, mgsm_prompts, mgsm_golds, mgsm_questions,
            base_ppl_en, base_ppl_ja, args.steps, args.micro_batch, args.grad_accum, args.lr,
            max_new_tokens=128, n_latency=args.n_latency, seed=args.seed, device=device,
        )
        save_progress(out_dir, config, arms)
    else:
        print("  Skipping saved arm: eq_short_lora", flush=True)

    # 5. Arm 4: turbo_eq_short_t2 (v1, init_beta=0.15)
    if "turbo_eq_short_t2" not in arms:
        arms["turbo_eq_short_t2"] = train_and_eval_turbo_arm(
            "turbo_eq_short_t2", args.model, core_start, core_end, 2, train_items, "eq_short", tokenizer,
            gsm_prompts, gsm_golds, gsm_questions, mgsm_prompts, mgsm_golds, mgsm_questions,
            base_ppl_en, base_ppl_ja, probe_enc, ref_probe_logits,
            args.steps, args.micro_batch, args.grad_accum, args.lr, args.adapter_lr,
            max_new_tokens=128, n_latency=args.n_latency, seed=args.seed, out_dir=out_dir, device=device,
            init_beta=0.15, gate_lr=None,
        )
        save_progress(out_dir, config, arms)
    else:
        print("  Skipping saved arm: turbo_eq_short_t2", flush=True)

    # 6. Arm 5: turbo_eq_short_t2_beta07 (unchoked residual blending, init_beta=0.7)
    if "turbo_eq_short_t2_beta07" not in arms:
        arms["turbo_eq_short_t2_beta07"] = train_and_eval_turbo_arm(
            "turbo_eq_short_t2_beta07", args.model, core_start, core_end, 2, train_items, "eq_short", tokenizer,
            gsm_prompts, gsm_golds, gsm_questions, mgsm_prompts, mgsm_golds, mgsm_questions,
            base_ppl_en, base_ppl_ja, probe_enc, ref_probe_logits,
            args.steps, args.micro_batch, args.grad_accum, 2e-4, 1e-3,
            max_new_tokens=128, n_latency=args.n_latency, seed=args.seed, out_dir=out_dir, device=device,
            init_beta=0.7, gate_lr=3e-3,
        )
        save_progress(out_dir, config, arms)
    else:
        print("  Skipping saved arm: turbo_eq_short_t2_beta07", flush=True)

    # 7. Arm 6: turbo_eq_short_t3_beta05 (unchoked residual blending, T=3 deep sup, init_beta=0.5)
    if "turbo_eq_short_t3_beta05" not in arms:
        arms["turbo_eq_short_t3_beta05"] = train_and_eval_turbo_arm(
            "turbo_eq_short_t3_beta05", args.model, core_start, core_end, 3, train_items, "eq_short", tokenizer,
            gsm_prompts, gsm_golds, gsm_questions, mgsm_prompts, mgsm_golds, mgsm_questions,
            base_ppl_en, base_ppl_ja, probe_enc, ref_probe_logits,
            args.steps, args.micro_batch, args.grad_accum, 2e-4, 1e-3,
            max_new_tokens=128, n_latency=args.n_latency, seed=args.seed, out_dir=out_dir, device=device,
            init_beta=0.5, gate_lr=3e-3,
        )
        save_progress(out_dir, config, arms)
    else:
        print("  Skipping saved arm: turbo_eq_short_t3_beta05", flush=True)

    # 8. Bilingual Pass-0 Router attached to the best completed Turbo arm
    turbo_candidates = [
        arms[k] for k in ("turbo_eq_short_t2", "turbo_eq_short_t2_beta07", "turbo_eq_short_t3_beta05")
        if k in arms and "checkpoint" in arms[k]
    ]
    best_arm = max(
        turbo_candidates,
        key=lambda a: a["gsm8k_en"]["accuracy"] + a["mgsm_ja"]["accuracy"],
    )
    print(f"\nSelected best Turbo arm for Bilingual Router: {best_arm['arm']}", flush=True)

    router_res = train_and_eval_bilingual_router(
        best_arm, args.model, core_start, core_end, train_items, tokenizer,
        gsm_prompts, mgsm_prompts, probe_enc, ref_probe_logits,
        n_latency=args.n_latency, seed=args.seed, device=device,
    )

    save_progress(out_dir, config, arms, router_res)
    print(f"\nSaved Milestone 10 results to {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
