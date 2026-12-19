"""Milestone 3: Auto-Turbo (Self-Routing Zero-Forgetting Thinking Turbo) on Japanese Qwen2.5-0.5B.

Demonstrates end-to-end autonomous thinking control on a real Japanese SLM:
1. Trains ZeroForgettingTurboLM on Japanese multi-hop reasoning (D=1..3).
2. Trains a tiny Pass-0 Entry Router (~57K params) on frozen Pass-0 hidden states
   with HARD NEGATIVES (ordinary Japanese sentences containing the same keywords
   like 規則/大阪/京都/出発/最終地点) so the router cannot cheat via keyword matching.
3. Evaluates on a strictly disjoint mixed workload:
   - Unseen General Japanese (12 normal + 12 hard negatives) -> expects Auto-OFF (T=1, 0.0 forgetting)
   - Unseen Reasoning ID (D=1..3) -> expects Auto-ON with depth-proportional early exit!
   - Unseen Reasoning OOD (D=4..6) -> expects Auto-ON with deeper dynamic loops!
   - Unseen Paraphrase Reasoning -> tests structural generalization of the router!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from looped_slm.auto_turbo import AutoTurboLM
from looped_slm.tasks.pointer_chasing import _sample_pointer_example, generate_pointer_split
from looped_slm.trainer import set_seed
from looped_slm.turbo import ZeroForgettingTurboLM

# Reuse Japanese entity selection & direct encoding helpers from Milestone 2
from run_m2_turbo_vs_cot import (
    GENERAL_JA_TEXTS,
    compute_general_ppl,
    encode_direct_batch,
    format_direct_prompt,
    select_entity_names,
)


# ---------------------------------------------------------------------------
# Router training negatives (normal + hard negatives) — strictly disjoint from eval!
# ---------------------------------------------------------------------------
TRAIN_GENERAL_NORMAL = [
    "日本の首都はどこですか？",
    "光合成の仕組みを小学生にもわかるように説明してください。",
    "Pythonでリストの要素を降順に並べ替える方法を教えてください。",
    "コーヒー豆の焙煎度合いによる味の違いは何ですか？",
    "太陽系で最も大きい惑星の名前は何ですか？",
    "健康的な睡眠をとるために気をつけるべき習慣を3つ挙げてください。",
    "相対性理論を提唱した物理学者は誰ですか？",
    "HTTPとHTTPSの主な違いを簡潔に教えてください。",
    "桜の開花予想はどのような気象データから計算されますか？",
    "味噌汁の基本的な出汁の取り方を教えてください。",
    "機械学習における過学習とはどのような現象ですか？",
    "世界遺産に登録されている日本の自然遺産をいくつか挙げてください。",
    "三角形の内角の和は何度ですか？",
    "クレジットカードとデビットカードの違いは何ですか？",
    "英語で「ありがとうございます」を丁寧に言う表現を教えてください。",
    "冷蔵庫で野菜を長持ちさせる保存のコツはありますか？",
    "インターネットのIPアドレスの役割を教えてください。",
    "免疫力を高めるために大切な栄養素は何ですか？",
    "新幹線が初めて開業したのは何年ですか？",
    "読書習慣を身につけるための簡単な方法を教えてください。",
]

TRAIN_GENERAL_HARD_NEG = [
    "大阪から京都へ電車で出発すると所要時間はどのくらいですか？",
    "学校の規則を守ることの大切さについて短くまとめてください。",
    "春から夏にかけて気温が上がる季節の変化を説明してください。",
    "山と川がつながる自然豊かな地域の観光の魅力は何ですか？",
    "秋と冬におすすめの京都の旅行プランを教えてください。",
    "最終地点の空港に到着する前に確認すべき手続きは何ですか？",
    "森と海がつながる生態系における栄養循環の役割を教えてください。",
    "星と月がきれいに見える季節や天気の条件は何ですか？",
    "会社の就業規則を変更する際に必要な手続きを教えてください。",
    "花と鳥が描かれた日本の伝統的な絵画の特徴は何ですか？",
    "風と雪が強い日に安全に外出するための注意点を教えてください。",
    "大阪の代表的な郷土料理と食文化の特徴を教えてください。",
    "交通規則の改正によって自転車の運転ルールはどう変わりましたか？",
    "早朝に出発する旅行で忘れ物を防ぐチェックリストを作ってください。",
    "京都の歴史的な寺社仏閣を1日で回るコツを教えてください。",
    "人と人がつながるコミュニティ運営で大切なことは何ですか？",
    "マラソンの最終地点であるゴール付近でのペース配分を教えてください。",
    "夏に山へ登る際の熱中症対策と持ち物を教えてください。",
    "川から海へ水が流れる過程で地形はどのように変化しますか？",
    "冬の雪景色が美しい温泉地の選び方を教えてください。",
]

# ---------------------------------------------------------------------------
# Strictly UNSEEN eval general Japanese prompts (12 normal + 12 hard negatives)
# ---------------------------------------------------------------------------
EVAL_GENERAL_NORMAL = [
    "日本の国会議事堂がある東京都の区はどこですか？",
    "半導体が現代の電子機器に欠かせない理由を簡潔に説明してください。",
    "TCPとUDPの通信方式の違いを教えてください。",
    "富士山の標高は何メートルですか？",
    "ビタミンCが多く含まれる果物をいくつか挙げてください。",
    "Gitでブランチをマージする基本的なコマンドを教えてください。",
    "地球の自転と公転の違いをわかりやすく説明してください。",
    "日本の消費税が初めて導入されたのは何年ですか？",
    "運動後にストレッチを行うメリットは何ですか？",
    "ピアノの鍵盤は全部でいくつありますか？",
    "クラウドコンピューティングの主な利点を3つ教えてください。",
    "台風が発生しやすい時期と海域の特徴を教えてください。",
]

EVAL_GENERAL_HARD_NEG = [
    "大阪と京都の文化的な違いを歴史的な背景から教えてください。",
    "図書館の利用規則で一般的に禁止されている行為は何ですか？",
    "出発前に新幹線の指定席を予約する方法を教えてください。",
    "春に咲く花の種類と開花時期の目安を教えてください。",
    "山から川へ流れた水が最終地点の海に着くまでの循環を説明してください。",
    "秋に森の葉が紅葉する生物学的なメカニズムは何ですか？",
    "規則正しい生活リズムを保つための朝の習慣を教えてください。",
    "夏の夜空で星と月を観察する際のおすすめの道具は何ですか？",
    "冬の強い風と雪から農作物を守る工夫には何がありますか？",
    "鳥が季節ごとに渡りを行うとき、どのように方角を知りますか？",
    "大阪から京都を経由して旅行する際の便利な切符を教えてください。",
    "地域のイベントを通じて住民同士がつながるメリットは何ですか？",
]


def format_paraphrase_prompt(ex, names: list[str]) -> str:
    """Unseen Japanese paraphrase template (never seen during router or turbo training)."""
    rules = "、".join(f"{names[u]}の次は{names[v]}" for u, v in ex.edges)
    return f"条件：{rules}。{names[ex.src]}から順にたどり着く終点は"


def main() -> None:
    p = argparse.ArgumentParser(description="Milestone 3: Auto-Turbo on Japanese Qwen2.5-0.5B")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--core-start", type=int, default=8)
    p.add_argument("--core-end", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-loops", type=int, default=8)
    p.add_argument("--conf-thresh", type=float, default=0.90)
    p.add_argument("--halt-thresh", type=float, default=0.50)
    p.add_argument("--load-turbo-ckpt", type=str, default="")
    p.add_argument("--save-ckpt", action="store_true", default=True)
    p.add_argument("--no-save-ckpt", dest="save_ckpt", action="store_false")
    p.add_argument("--out-dir", type=str, default="runs/m3_auto_turbo_v3_qwen05b_ja")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model_id} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    names, name_tok_ids = select_entity_names(tokenizer, "ja", k=16)
    print(f"Selected 16 JA entity names: {names}", flush=True)

    # Disjoint reasoning splits
    val_ex = generate_pointer_split(150, [1, 2, 3], args.seed * 10 + 2, num_nodes=16)
    va_h = {e.canonical_hash for e in val_ex}
    ood_ex = generate_pointer_split(150, [4, 5, 6], args.seed * 10 + 3, num_nodes=16, exclude_hashes=va_h)
    ood_h = {e.canonical_hash for e in ood_ex}
    para_ex = generate_pointer_split(30, [1, 2, 3], args.seed * 10 + 4, num_nodes=16, exclude_hashes=va_h | ood_h)
    eval_hashes = va_h | ood_h | {e.canonical_hash for e in para_ex}

    # Build model + ZeroForgettingTurboLM
    set_seed(args.seed)
    base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
    base_ppl = compute_general_ppl(
        lambda x, am: base.to(device)(input_ids=x, attention_mask=am, use_cache=False).logits,
        tokenizer,
        GENERAL_JA_TEXTS,
        device,
    )
    print(f"Unmodified Base General JA PPL: {base_ppl:.4f}", flush=True)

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
    auto_turbo = AutoTurboLM(turbo, router_bottleneck=64).to(device)

    # =========================================================================
    # Stage A: Train (or load) Zero-Forgetting Turbo Core
    # =========================================================================
    if args.load_turbo_ckpt:
        ckpt_path_in = Path(args.load_turbo_ckpt)
        print(f"\n=== Stage A: Loading saved TurboCore checkpoint from {ckpt_path_in} ===", flush=True)
        raw_ckpt = torch.load(ckpt_path_in, map_location=device, weights_only=True)
        # Filter out halting_gate.* so the new step-invariant halting gate is trained cleanly from scratch
        filtered = {k: v for k, v in raw_ckpt.items() if not k.startswith("halting_gate.")}
        missing, unexpected = auto_turbo.load_state_dict(filtered, strict=False)
        loaded_turbo_keys = [k for k in filtered if "lora_" in k or "turbo_adapter" in k]
        print(f"Loaded {len(filtered)} tensors ({len(loaded_turbo_keys)} turbo/LoRA); unexpected={len(unexpected)}", flush=True)
    else:
        print(f"\n=== Stage A: Training Zero-Forgetting Turbo Core ({args.max_steps} steps) ===", flush=True)
        turbo_params = [p_ for p_ in turbo.parameters() if p_.requires_grad]
        opt = torch.optim.AdamW(turbo_params, lr=args.lr, weight_decay=0.01)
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
                depths, lmin, lmax = [1, 2, 3], 4, 6

            t_loop = loop_rng.randint(lmin, lmax)
            exs = []
            while len(exs) < args.batch_size:
                ex = _sample_pointer_example(rng, depth=rng.choice(depths), num_nodes=16, num_distractor_chains=2)
                if ex is not None and ex.canonical_hash not in eval_hashes:
                    exs.append(ex)

            n_turbo = t_loop - 1
            x, am, pos, y, _, st = encode_direct_batch(exs, names, name_tok_ids, tokenizer, "ja", max_turbo_steps=n_turbo)
            x, am, pos, y, st = x.to(device), am.to(device), pos.to(device), y.to(device), st.to(device)
            bi = torch.arange(x.size(0), device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = turbo(x, attention_mask=am, num_loops=t_loop, return_all_steps=True)
                floss = F.cross_entropy(out["logits"][bi, pos], y)
                sloss = sum(F.cross_entropy(out["all_logits"][t][bi, pos], st[:, t - 1]) for t in range(1, t_loop)) / n_turbo
                loss = 0.5 * floss + 0.5 * sloss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(turbo_params, 1.0)
            opt.step()

            if step % 200 == 0:
                print(f"[TurboCore] step {step:3d}/{args.max_steps} D={depths} loss={loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # =========================================================================
    # Stage B: Train Tiny Pass-0 Entry Router (~57K params) on frozen h_0
    # =========================================================================
    router_params_n = sum(p_.numel() for p_ in auto_turbo.entry_router.parameters())
    print(f"\n=== Stage B: Training Pass-0 Entry Router ({router_params_n:,} params) with Hard Negatives ===", flush=True)
    router_pos_exs = generate_pointer_split(120, [1, 2, 3], args.seed * 10 + 9, num_nodes=16, exclude_hashes=eval_hashes)
    pos_prompts = [format_direct_prompt(ex, names, "ja") for ex in router_pos_exs]
    neg_prompts = TRAIN_GENERAL_NORMAL + TRAIN_GENERAL_HARD_NEG

    # Pre-extract frozen Pass-0 hidden states once (super fast!)
    auto_turbo.eval()
    h_list, y_list = [], []
    for txt in pos_prompts:
        enc = tokenizer(txt, return_tensors="pt").to(device)
        h0_q, *_ = auto_turbo.extract_pass0_state(enc["input_ids"], enc["attention_mask"])
        h_list.append(h0_q.float().cpu())
        y_list.append(1.0)
    for txt in neg_prompts:
        enc = tokenizer(txt, return_tensors="pt").to(device)
        h0_q, *_ = auto_turbo.extract_pass0_state(enc["input_ids"], enc["attention_mask"])
        h_list.append(h0_q.float().cpu())
        y_list.append(0.0)

    H_train = torch.cat(h_list, dim=0).to(device)  # (N, D)
    Y_train = torch.tensor(y_list, dtype=torch.float32, device=device)

    r_opt = torch.optim.AdamW(auto_turbo.entry_router.parameters(), lr=2e-3, weight_decay=0.05)
    for ep in range(1, 201):
        auto_turbo.entry_router.train()
        r_opt.zero_grad(set_to_none=True)
        r_logits = auto_turbo.entry_router(H_train)
        r_loss = F.binary_cross_entropy_with_logits(r_logits, Y_train)
        r_loss.backward()
        r_opt.step()
    auto_turbo.eval()
    with torch.no_grad():
        tr_preds = (torch.sigmoid(auto_turbo.entry_router(H_train)) >= 0.5).float()
        print(f"[EntryRouter] 200 epochs done: loss={r_loss.item():.5f} train_acc={(tr_preds == Y_train).float().mean().item():.4f}", flush=True)

    # =========================================================================
    # Stage B2: Train Step-Invariant h_t-only Halting Gate (balanced T=3, 4 ONLY!)
    # =========================================================================
    halt_params_n = sum(p_.numel() for p_ in auto_turbo.halting_gate.parameters())
    print(f"\n=== Stage B2: Training Step-Invariant h_t-only Halting Gate ({halt_params_n:,} params, balanced T=3,4) ===", flush=True)
    halt_exs = generate_pointer_split(240, [1, 2, 3], args.seed * 10 + 11, num_nodes=16, exclude_hashes=eval_hashes)
    ht_list, hy_list = [], []
    for ex in halt_exs:
        txt = format_direct_prompt(ex, names, "ja")
        enc = tokenizer(txt, return_tensors="pt").to(device)
        # num_loops=5 -> returns 4 turbo passes t=1..4 (total loops T=2..5)
        traj = auto_turbo.extract_turbo_trajectory(enc["input_ids"], enc["attention_mask"], num_loops=5)
        # Train STRICTLY on balanced steps t_idx in (2, 3) (T=3, 4), where BOTH
        # converged (y=1) and still-hopping (y=0) examples exist!
        for t_idx in (2, 3):
            h_t_q, _ = traj[t_idx - 1]
            ht_list.append(h_t_q)
            hy_list.append(1.0 if t_idx >= ex.depth + 1 else 0.0)

    HT_train = torch.cat(ht_list, dim=0).to(device)
    HY_train = torch.tensor(hy_list, dtype=torch.float32, device=device)

    h_opt = torch.optim.AdamW(auto_turbo.halting_gate.parameters(), lr=2e-3, weight_decay=0.1)
    for ep in range(1, 201):
        auto_turbo.halting_gate.train()
        h_opt.zero_grad(set_to_none=True)
        h_logits = auto_turbo.halting_gate(HT_train)
        h_loss = F.binary_cross_entropy_with_logits(h_logits, HY_train)
        h_loss.backward()
        h_opt.step()
    auto_turbo.eval()
    with torch.no_grad():
        h_preds = (torch.sigmoid(auto_turbo.halting_gate(HT_train)) >= 0.5).float()
        print(
            f"[HaltingGate] 200 epochs done ({len(hy_list)} balanced steps, pos_rate={HY_train.mean().item():.3f}): "
            f"loss={h_loss.item():.5f} train_acc={(h_preds == HY_train).float().mean().item():.4f}",
            flush=True,
        )

    # Save adapter / router / halting weights for fast threshold sweeps without retraining
    out_dir = Path(args.out_dir) / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_ckpt:
        ckpt_state = {
            k: v.detach().cpu()
            for k, v in auto_turbo.state_dict().items()
            if ("lora_" in k or "turbo_adapter" in k or "entry_router" in k or "halting_gate" in k)
        }
        ckpt_path = out_dir / "auto_turbo_adapters.pt"
        torch.save(ckpt_state, ckpt_path)
        print(f"Saved adapter/router/halting checkpoint to {ckpt_path} ({len(ckpt_state)} tensors)", flush=True)

    # =========================================================================
    # Stage C: Full Mixed-Workload Evaluation (Real batch_size=1 + Latency!)
    # =========================================================================
    print("\n=== Stage C: Mixed-Workload Auto-Turbo v2 Evaluation ===", flush=True)

    # 1. Unseen General Japanese (Normal + Hard Negatives)
    gen_normal_stats = {"n": len(EVAL_GENERAL_NORMAL), "fp_turbo": 0, "lat_ms": [], "p_turbo": []}
    gen_hard_stats = {"n": len(EVAL_GENERAL_HARD_NEG), "fp_turbo": 0, "lat_ms": [], "p_turbo": []}

    # Warmup
    for txt in EVAL_GENERAL_NORMAL[:3]:
        enc = tokenizer(txt, return_tensors="pt").to(device)
        _ = auto_turbo.infer_single(
            enc["input_ids"], enc["attention_mask"], max_loops=args.max_loops,
            halting_mode="latent_gate", halt_thresh=args.halt_thresh, conf_thresh=args.conf_thresh,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()

    for label_name, texts, stats in [
        ("general_normal", EVAL_GENERAL_NORMAL, gen_normal_stats),
        ("general_hard_neg", EVAL_GENERAL_HARD_NEG, gen_hard_stats),
    ]:
        for txt in texts:
            enc = tokenizer(txt, return_tensors="pt").to(device)
            t_q = time.perf_counter()
            res = auto_turbo.infer_single(
                enc["input_ids"], enc["attention_mask"], max_loops=args.max_loops,
                halting_mode="latent_gate", halt_thresh=args.halt_thresh, conf_thresh=args.conf_thresh,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            stats["lat_ms"].append((time.perf_counter() - t_q) * 1000.0)
            stats["fp_turbo"] += int(res["turbo_activated"])
            stats["p_turbo"].append(round(res["p_turbo"], 4))
        print(
            f"  {label_name:18s}: false_positive_turbo={stats['fp_turbo']}/{stats['n']} "
            f"({100*stats['fp_turbo']/stats['n']:.1f}%) | mean_lat={sum(stats['lat_ms'])/stats['n']:.2f} ms",
            flush=True,
        )

    # 2. General JA PPL under Auto-Turbo (routed autonomously!)
    auto_ppl_fp = 0
    def auto_ppl_fn(x, am):
        nonlocal auto_ppl_fp
        res = auto_turbo.infer_single(
            x, am, max_loops=args.max_loops,
            halting_mode="latent_gate", halt_thresh=args.halt_thresh, conf_thresh=args.conf_thresh,
        )
        auto_ppl_fp += int(res["turbo_activated"])
        return res["logits"]
    auto_gen_ppl = compute_general_ppl(auto_ppl_fn, tokenizer, GENERAL_JA_TEXTS, device)
    print(f"  Auto-Turbo General JA PPL: {auto_gen_ppl:.4f} (base={base_ppl:.4f}, delta={auto_gen_ppl-base_ppl:+.4f}, turbo_triggers={auto_ppl_fp}/{len(GENERAL_JA_TEXTS)})", flush=True)

    # 3. Reasoning ID (D=1..3), OOD (D=4..6), and Unseen Paraphrase:
    #    Compare latent_gate (v2, Coda once) vs coda_conf (v1, Coda every step) vs fixed_T6
    def eval_reasoning_split(split_name: str, exs, prompt_fn):
        cor_v2 = cor_v1 = cor_fixed6 = activated = 0
        loops_v2, loops_v1 = [], []
        lat_v2, lat_v1, lat_fixed6 = [], [], []
        by_d_cor_v2: dict[int, int] = {}
        by_d_cor_v1: dict[int, int] = {}
        by_d_cor_f6: dict[int, int] = {}
        by_d_tot: dict[int, int] = {}
        by_d_loops_v2: dict[int, list[int]] = {}
        by_d_loops_v1: dict[int, list[int]] = {}

        for ex in exs:
            txt = prompt_fn(ex, names)
            enc = tokenizer(txt, return_tensors="pt").to(device)
            q_idx = enc["input_ids"].size(1) - 1
            target_id = name_tok_ids[ex.sink]

            # Auto-Turbo v2 (latent_gate — Coda ONCE)
            t_q = time.perf_counter()
            res_v2 = auto_turbo.infer_single(
                enc["input_ids"], enc["attention_mask"], max_loops=args.max_loops,
                halting_mode="latent_gate", halt_thresh=args.halt_thresh, conf_thresh=args.conf_thresh,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_v2.append((time.perf_counter() - t_q) * 1000.0)
            ok_v2 = int(int(res_v2["logits"][0, q_idx].argmax().item()) == target_id)
            cor_v2 += ok_v2
            activated += int(res_v2["turbo_activated"])
            loops_v2.append(res_v2["loops_used"])

            # Auto-Turbo v1 (coda_conf — Coda EVERY step)
            t_v1 = time.perf_counter()
            res_v1 = auto_turbo.infer_single(
                enc["input_ids"], enc["attention_mask"], max_loops=args.max_loops,
                halting_mode="coda_conf", halt_thresh=args.halt_thresh, conf_thresh=args.conf_thresh,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_v1.append((time.perf_counter() - t_v1) * 1000.0)
            ok_v1 = int(int(res_v1["logits"][0, q_idx].argmax().item()) == target_id)
            cor_v1 += ok_v1
            loops_v1.append(res_v1["loops_used"])

            # Fixed T=6 comparison
            t_f = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                f_out = turbo(enc["input_ids"], attention_mask=enc["attention_mask"], num_loops=6)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_fixed6.append((time.perf_counter() - t_f) * 1000.0)
            ok_f6 = int(int(f_out["logits"][0, q_idx].argmax().item()) == target_id)
            cor_fixed6 += ok_f6

            by_d_tot[ex.depth] = by_d_tot.get(ex.depth, 0) + 1
            by_d_cor_v2[ex.depth] = by_d_cor_v2.get(ex.depth, 0) + ok_v2
            by_d_cor_v1[ex.depth] = by_d_cor_v1.get(ex.depth, 0) + ok_v1
            by_d_cor_f6[ex.depth] = by_d_cor_f6.get(ex.depth, 0) + ok_f6
            by_d_loops_v2.setdefault(ex.depth, []).append(res_v2["loops_used"])
            by_d_loops_v1.setdefault(ex.depth, []).append(res_v1["loops_used"])

        n = len(exs)
        out = {
            "n": n,
            "turbo_recall": round(activated / n, 4),
            "v2_latent_gate_acc": round(cor_v2 / n, 4),
            "v1_coda_conf_acc": round(cor_v1 / n, 4),
            "fixed_T6_acc": round(cor_fixed6 / n, 4),
            "v2_mean_loops": round(sum(loops_v2) / n, 2),
            "v1_mean_loops": round(sum(loops_v1) / n, 2),
            "v2_mean_lat_ms": round(sum(lat_v2) / n, 2),
            "v1_mean_lat_ms": round(sum(lat_v1) / n, 2),
            "fixed6_mean_lat_ms": round(sum(lat_fixed6) / n, 2),
            "v2_acc_by_depth": {str(d): round(by_d_cor_v2[d] / by_d_tot[d], 4) for d in sorted(by_d_tot)},
            "v1_acc_by_depth": {str(d): round(by_d_cor_v1[d] / by_d_tot[d], 4) for d in sorted(by_d_tot)},
            "fixed6_acc_by_depth": {str(d): round(by_d_cor_f6[d] / by_d_tot[d], 4) for d in sorted(by_d_tot)},
            "v2_mean_loops_by_depth": {str(d): round(sum(v) / len(v), 2) for d, v in sorted(by_d_loops_v2.items())},
            "v1_mean_loops_by_depth": {str(d): round(sum(v) / len(v), 2) for d, v in sorted(by_d_loops_v1.items())},
        }
        print(
            f"  {split_name:18s}: recall={out['turbo_recall']:.3f} | "
            f"v2_acc={out['v2_latent_gate_acc']:.4f} (T={out['v2_mean_loops']:.2f}, {out['v2_mean_lat_ms']:.1f}ms) | "
            f"v1_acc={out['v1_coda_conf_acc']:.4f} (T={out['v1_mean_loops']:.2f}, {out['v1_mean_lat_ms']:.1f}ms) | "
            f"T6={out['fixed_T6_acc']:.4f} ({out['fixed6_mean_lat_ms']:.1f}ms)",
            flush=True,
        )
        print(f"    v2 loops/depth: {out['v2_mean_loops_by_depth']} | acc/depth: {out['v2_acc_by_depth']}", flush=True)
        return out

    id_res = eval_reasoning_split("reasoning_id_1_3", val_ex, lambda e, ns: format_direct_prompt(e, ns, "ja"))
    ood_res = eval_reasoning_split("reasoning_ood_4_6", ood_ex, lambda e, ns: format_direct_prompt(e, ns, "ja"))
    para_res = eval_reasoning_split("reasoning_paraphrase", para_ex, format_paraphrase_prompt)

    # 4. Mixed 50% General + 50% Reasoning (ID+OOD) Average Latency
    mean_gen_lat = (sum(gen_normal_stats["lat_ms"]) + sum(gen_hard_stats["lat_ms"])) / (gen_normal_stats["n"] + gen_hard_stats["n"])
    mean_reason_lat_v2 = 0.5 * (id_res["v2_mean_lat_ms"] + ood_res["v2_mean_lat_ms"])
    mean_reason_lat_v1 = 0.5 * (id_res["v1_mean_lat_ms"] + ood_res["v1_mean_lat_ms"])
    mean_reason_lat_fixed6 = 0.5 * (id_res["fixed6_mean_lat_ms"] + ood_res["fixed6_mean_lat_ms"])
    mixed_v2_ms = round(0.5 * mean_gen_lat + 0.5 * mean_reason_lat_v2, 2)
    mixed_v1_ms = round(0.5 * mean_gen_lat + 0.5 * mean_reason_lat_v1, 2)
    mixed_fixed6_ms = round(mean_reason_lat_fixed6, 2)
    print(
        f"\n  Mixed 50/50 Workload Latency: v2(latent_gate)={mixed_v2_ms} ms/q | "
        f"v1(coda_conf)={mixed_v1_ms} ms/q | Fixed T=6={mixed_fixed6_ms} ms/q "
        f"(v2 speedup vs T=6: {mixed_fixed6_ms/mixed_v2_ms:.2f}x, vs v1: {mixed_v1_ms/mixed_v2_ms:.2f}x)",
        flush=True,
    )

    # 5. Transparent halt_thresh diagnostic sweep (report only, no OOD tuning!)
    print("\n=== Diagnostic halt_thresh Sweep (Report Only) ===", flush=True)
    thresh_sweep = {}
    for th in [0.45, 0.50, 0.60, 0.70]:
        row = {}
        for s_name, exs in [("id", val_ex), ("ood", ood_ex)]:
            cor = 0
            ls = []
            for ex in exs:
                txt = format_direct_prompt(ex, names, "ja")
                enc = tokenizer(txt, return_tensors="pt").to(device)
                q_idx = enc["input_ids"].size(1) - 1
                res = auto_turbo.infer_single(
                    enc["input_ids"], enc["attention_mask"], max_loops=args.max_loops,
                    halting_mode="latent_gate", halt_thresh=th,
                )
                cor += int(int(res["logits"][0, q_idx].argmax().item()) == name_tok_ids[ex.sink])
                ls.append(res["loops_used"])
            row[s_name] = {"acc": round(cor / len(exs), 4), "mean_T": round(sum(ls) / len(ls), 2)}
        thresh_sweep[str(th)] = row
        print(f"  halt_thresh={th:.2f} | ID: acc={row['id']['acc']:.4f} T={row['id']['mean_T']:.2f} | OOD: acc={row['ood']['acc']:.4f} T={row['ood']['mean_T']:.2f}", flush=True)

    summary = {
        "args": vars(args),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "router_params": router_params_n,
        "halting_gate_params": halt_params_n,
        "base_general_ppl": base_ppl,
        "auto_turbo_general_ppl": auto_gen_ppl,
        "auto_turbo_general_ppl_delta": round(auto_gen_ppl - base_ppl, 4),
        "general_normal": {"n": gen_normal_stats["n"], "fp_turbo": gen_normal_stats["fp_turbo"], "mean_lat_ms": round(sum(gen_normal_stats["lat_ms"]) / gen_normal_stats["n"], 2)},
        "general_hard_neg": {"n": gen_hard_stats["n"], "fp_turbo": gen_hard_stats["fp_turbo"], "mean_lat_ms": round(sum(gen_hard_stats["lat_ms"]) / gen_hard_stats["n"], 2)},
        "reasoning_id": id_res,
        "reasoning_ood": ood_res,
        "reasoning_paraphrase": para_res,
        "mixed_50_50_latency_ms": {
            "v2_latent_gate": mixed_v2_ms,
            "v1_coda_conf": mixed_v1_ms,
            "fixed_T6": mixed_fixed6_ms,
        },
        "halt_thresh_sweep": thresh_sweep,
    }
    sp = out_dir / "summary.json"
    sp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Milestone 3 Auto-Turbo v3 results to {sp}", flush=True)


if __name__ == "__main__":
    main()
