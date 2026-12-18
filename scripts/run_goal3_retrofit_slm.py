"""Goal 3: Looped Retrofitting on a Real Pretrained Ultra-Small SLM (SmolLM2-135M).

Tests whether looping the middle 10 layers of a real 135M pretrained LLM with
LoRA + zero-init Input Injection + Markovian loop_norm + Latent Trajectory Shaping
beats Standard LoRA (same parameter budget!) on natural-language multi-hop
reasoning (ID: D=1..3, OOD: D=4..6, zero CoT tokens).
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

from looped_slm.retrofit import RetrofittedLoopedLlama
from looped_slm.tasks.pointer_chasing import _sample_pointer_example, generate_pointer_split
from looped_slm.trainer import set_seed


# Single-token entity names (verified against tokenizer at runtime)
CANDIDATE_NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Henry",
    "Ivan", "Jack", "Kate", "Liam", "Mia", "Noah", "Owen", "Paul",
    "Quinn", "Rose", "Sam", "Tom", "Uma", "Victor", "Wendy", "Zoe",
]


def select_single_token_names(tokenizer, k: int = 16) -> tuple[list[str], list[int]]:
    names, ids = [], []
    for name in CANDIDATE_NAMES:
        toks = tokenizer.encode(" " + name, add_special_tokens=False)
        if len(toks) == 1:
            names.append(name)
            ids.append(toks[0])
        if len(names) == k:
            break
    assert len(names) == k, f"Only found {len(names)} single-token names"
    return names, ids


def format_nl_prompt(ex, names: list[str]) -> str:
    rules = ". ".join(f"{names[u]} leads to {names[v]}" for u, v in ex.edges)
    return f"Rules: {rules}. Starting from {names[ex.src]}, the final destination is"


def encode_nl_batch(examples, names: list[str], name_tok_ids: list[int], tokenizer, max_t: int = 1):
    prompts = [format_nl_prompt(ex, names) for ex in examples]
    enc = tokenizer(prompts, padding=True, return_tensors="pt")
    input_ids = enc["input_ids"]
    attn_mask = enc["attention_mask"]
    # Position of last non-pad token (predicts the next token = " <Name>")
    ans_pos = attn_mask.sum(dim=1) - 1
    targets = torch.tensor([name_tok_ids[ex.sink] for ex in examples], dtype=torch.long)
    depths = [ex.depth for ex in examples]

    trajs = []
    for ex in examples:
        nxt = {u: v for u, v in ex.edges}
        chain = [ex.src]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        trajs.append([name_tok_ids[chain[min(t, ex.depth)]] for t in range(1, max_t + 1)])
    step_targets = torch.tensor(trajs, dtype=torch.long)
    return input_ids, attn_mask, ans_pos, targets, depths, step_targets


@torch.no_grad()
def eval_nl_sweep(model, examples, names, name_tok_ids, tokenizer, device, sweep_loops: list[int], batch_size: int = 32):
    model.eval()
    max_t = max(sweep_loops)
    cor = {t: 0 for t in sweep_loops}
    tot = {t: 0 for t in sweep_loops}
    d_cor = {t: {} for t in sweep_loops}
    d_tot = {t: {} for t in sweep_loops}

    for i in range(0, len(examples), batch_size):
        chunk = examples[i : i + batch_size]
        x, am, pos, y, depths, _ = encode_nl_batch(chunk, names, name_tok_ids, tokenizer, max_t=1)
        x, am, pos, y = x.to(device), am.to(device), pos.to(device), y.to(device)
        bi = torch.arange(x.size(0), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x, attention_mask=am, num_loops=max_t, return_all_steps=True)
        for t in sweep_loops:
            preds = out["all_logits"][t - 1][bi, pos].argmax(dim=-1)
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


def main() -> None:
    p = argparse.ArgumentParser(description="Goal 3: Looped Retrofitting on SmolLM2-135M")
    p.add_argument("--model-id", type=str, default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--only-looped", action="store_true", default=False)
    p.add_argument("--out-dir", type=str, default="runs/goal3_retrofit_smollm2")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model_id} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    names, name_tok_ids = select_single_token_names(tokenizer, k=16)
    print(f"Selected 16 single-token entity names: {names}", flush=True)

    # Disjoint eval splits: ID D=1..3, OOD D=4..6
    val_ex = generate_pointer_split(300, [1, 2, 3], args.seed * 10 + 2, num_nodes=16)
    va_h = {e.canonical_hash for e in val_ex}
    ood_ex = generate_pointer_split(300, [4, 5, 6], args.seed * 10 + 3, num_nodes=16, exclude_hashes=va_h)
    eval_hashes = va_h | {e.canonical_hash for e in ood_ex}

    # 0. Verify lossless retrofit identity at init!
    base_check = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device)
    retro_check = RetrofittedLoopedLlama(base_check, core_start=10, core_end=20, use_loop_norm=True).to(device)
    test_x, test_am, _, _, _, _ = encode_nl_batch(val_ex[:2], names, name_tok_ids, tokenizer)
    with torch.no_grad():
        ref_logits = base_check(test_x.to(device), attention_mask=test_am.to(device)).logits
        ret_logits = retro_check(test_x.to(device), attention_mask=test_am.to(device), num_loops=1)["logits"]
        max_diff = (ref_logits - ret_logits).abs().max().item()
    print(f"Lossless retrofit identity check (T=1 vs unmodified base): max_diff={max_diff:.6f}", flush=True)
    del base_check, retro_check
    torch.cuda.empty_cache()

    out_dir = Path(args.out_dir) / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {"args": vars(args), "lossless_init_max_diff": max_diff, "models": {}}
    )

    run_list = [("smollm2_looped_retrofit", True, [1, 2, 3, 4, 6])] if args.only_looped else [
        ("smollm2_standard_lora", False, [1]),
        ("smollm2_looped_retrofit", True, [1, 2, 3, 4, 6]),
    ]
    for name, is_looped, sweep_loops in run_list:
        set_seed(args.seed)
        base = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            layers_to_transform=list(range(10, 20)),
            lora_dropout=0.0,
            bias="none",
        )
        peft_model = get_peft_model(base, lora_cfg)
        model = RetrofittedLoopedLlama(peft_model, core_start=10, core_end=20, use_loop_norm=is_looped).to(device)
        # Keep adapter & loop_norm in fp32/bf16 trainable
        for p_param in model.loop_adapter.parameters():
            p_param.requires_grad = is_looped
        for p_param in model.loop_norm.parameters():
            p_param.requires_grad = is_looped

        trainable_params = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
        total_params = sum(p_.numel() for p_ in model.parameters())
        print(f"\n=== Training {name} (trainable={trainable_params:,} / total={total_params:,}) ===", flush=True)

        opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=args.lr, weight_decay=0.01)
        data_rng = random.Random(args.seed * 100 + 7)
        loop_rng = random.Random(args.seed * 100 + 99)
        t0 = time.perf_counter()

        for step in range(1, args.max_steps + 1):
            model.train()
            depths = [1] if step <= args.max_steps // 4 else ([1, 2] if step <= args.max_steps // 2 else [1, 2, 3])
            t_loop = loop_rng.randint(2, 4) if (is_looped and step > args.max_steps // 4) else (2 if is_looped else 1)

            exs = []
            while len(exs) < args.batch_size:
                ex = _sample_pointer_example(data_rng, depth=data_rng.choice(depths), num_nodes=16, num_distractor_chains=2)
                if ex is not None and ex.canonical_hash not in eval_hashes:
                    exs.append(ex)

            x, am, pos, y, _, st = encode_nl_batch(exs, names, name_tok_ids, tokenizer, max_t=t_loop)
            x, am, pos, y, st = x.to(device), am.to(device), pos.to(device), y.to(device), st.to(device)
            bi = torch.arange(x.size(0), device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x, attention_mask=am, num_loops=t_loop, return_all_steps=is_looped)
                floss = F.cross_entropy(out["logits"][bi, pos], y)
                if is_looped:
                    sloss = sum(F.cross_entropy(out["all_logits"][t][bi, pos], st[:, t]) for t in range(t_loop)) / t_loop
                    loss = 0.5 * floss + 0.5 * sloss
                else:
                    loss = floss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_ for p_ in model.parameters() if p_.requires_grad], 1.0)
            opt.step()

            if step % args.eval_every == 0 or step == args.max_steps:
                te = [3] if is_looped else [1]
                vr = eval_nl_sweep(model, val_ex, names, name_tok_ids, tokenizer, device, te)
                print(
                    f"[{name}] [step {step:3d}/{args.max_steps} D={depths}] "
                    f"loss={loss.item():.4f} | val_id(T={te[0]}:{vr[str(te[0])]['accuracy']:.3f}) ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

        id_res = eval_nl_sweep(model, val_ex, names, name_tok_ids, tokenizer, device, sweep_loops)
        ood_res = eval_nl_sweep(model, ood_ex, names, name_tok_ids, tokenizer, device, sweep_loops)
        print(f"\n--- {name} Final Results ---", flush=True)
        for t in sweep_loops:
            print(f"  T={t} | ID(1-3)={id_res[str(t)]['accuracy']:.4f} {id_res[str(t)]['by_depth']} | OOD(4-6)={ood_res[str(t)]['accuracy']:.4f} {ood_res[str(t)]['by_depth']}", flush=True)

        summary["models"][name] = {
            "trainable_params": trainable_params,
            "total_params": total_params,
            "train_seconds": round(time.perf_counter() - t0, 2),
            "eval_id": id_res,
            "eval_ood": ood_res,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        del model, peft_model, base
        torch.cuda.empty_cache()

    print(f"\nSaved Goal 3 results to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
