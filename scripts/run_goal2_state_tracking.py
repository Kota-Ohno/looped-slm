"""Goal 2: Cross-Task Generalization on Task C (Global State Tracking).

Compares same-parameter Standard Transformer (4L, ~0.85M) vs Markovian
Looped SLM (4L + loop_norm + Latent Trajectory Shaping, ~0.86M) on sequential
multi-register SWP/CPY state tracking:
- Train / ID-Val: D in [1, 4] active ops (padded with NOPs up to 8 slots)
- OOD Test:       D in [5, 8] active ops (zero NOPs at D=8 — 2x deeper!)
- Zero-leakage hash exclusion + online streaming.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from looped_slm.model import LoopedTransformerLM, ModelConfig
from looped_slm.tasks.implication import collate_implication_batch
from looped_slm.tasks.state_tracking import (
    StateTrackingDataset,
    StateTrackingVocab,
    generate_state_split,
    sample_state_example,
)
from looped_slm.trainer import evaluate_loop_sweep, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Goal 2: Global State Tracking Standard vs Looped SLM")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=352)
    p.add_argument("--num-regs", type=int, default=6)
    p.add_argument("--num-vals", type=int, default=16)
    p.add_argument("--total-slots", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=800)
    p.add_argument("--shaping-weight", type=float, default=0.5)
    p.add_argument("--out-dir", type=str, default="runs/goal2_state_tracking")
    return p.parse_args()


def sample_online_state_batch(
    rng: random.Random,
    batch_size: int,
    depths: list[int],
    vocab: StateTrackingVocab,
    exclude_hashes: set[str],
    num_regs: int,
    num_vals: int,
    total_slots: int,
    max_t: int,
) -> dict[str, torch.Tensor]:
    sep_id = vocab.stoi[vocab.SEP]
    q_id = vocab.stoi[vocab.QUERY]
    items = []
    trajs = []
    while len(items) < batch_size:
        d = rng.choice(depths)
        ex = sample_state_example(rng, depth=d, num_regs=num_regs, num_vals=num_vals, total_slots=total_slots)
        if ex.canonical_hash in exclude_hashes:
            continue
        ids = [vocab.bos_id]
        for r_idx, v_idx in enumerate(ex.init_vals):
            ids.append(vocab.reg_id(r_idx))
            ids.append(vocab.val_id(v_idx))
        for op_type, ra, rb in ex.ops:
            ids.append(sep_id)
            ids.append(vocab.stoi[op_type])
            ids.append(vocab.reg_id(ra))
            ids.append(vocab.reg_id(rb))
        ids.extend([q_id, vocab.reg_id(ex.query_reg)])
        n_s = len(ex.step_vals)
        step_targets = [vocab.val_id(ex.step_vals[min(t, n_s - 1)]) for t in range(max_t)]
        items.append({"input_ids": ids, "target_id": vocab.val_id(ex.final_val), "depth": ex.depth, "length": len(ids)})
        trajs.append(step_targets)

    batch = collate_implication_batch(items, pad_id=vocab.pad_id)
    batch["step_targets"] = torch.tensor(trajs, dtype=torch.long)
    return batch


def cosine_lr(step: int, max_steps: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, max_steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p))))


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    val_ex = generate_state_split(
        1600, [1, 2, 3, 4], args.seed * 10 + 2, args.num_regs, args.num_vals, total_slots=args.total_slots
    )
    va_h = {e.canonical_hash for e in val_ex}
    ood_ex = generate_state_split(
        1600, [5, 6, 7, 8], args.seed * 10 + 3, args.num_regs, args.num_vals, exclude_hashes=va_h, total_slots=args.total_slots
    )
    eval_hashes = va_h | {e.canonical_hash for e in ood_ex}
    print(f"Fixed 0-leakage State Tracking splits: val_id={len(val_ex)}, test_ood={len(ood_ex)}", flush=True)

    vocab = StateTrackingVocab(num_regs=args.num_regs, num_vals=args.num_vals)
    max_seq_len = 96
    col = partial(collate_implication_batch, pad_id=vocab.pad_id)
    val_loader = DataLoader(StateTrackingDataset(val_ex, vocab, max_seq_len), batch_size=256, shuffle=False, collate_fn=col)
    ood_loader = DataLoader(StateTrackingDataset(ood_ex, vocab, max_seq_len), batch_size=256, shuffle=False, collate_fn=col)

    conditions = [
        ("standard_param_4L", False, "none", False, [1]),
        ("looped_markov_4L", True, "concat_proj", True, [1, 2, 4, 6, 8, 12, 16]),
    ]

    out_dir = Path(args.out_dir) / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"args": vars(args), "models": {}}

    for name, is_looped, injection, use_shaping, sweep_loops in conditions:
        m_cfg = ModelConfig(
            vocab_size=vocab.vocab_size,
            max_seq_len=max_seq_len,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            n_prelude=1,
            n_core=2,
            n_coda=1,
            default_loops=args.total_slots if is_looped else 1,
            injection=injection,
            pos_encoding="learned",
            tie_embeddings=False,
            is_causal=False,
            pad_id=vocab.pad_id,
            loop_norm=is_looped,
        )
        set_seed(args.seed)
        model = LoopedTransformerLM(m_cfg).to(device)
        n_params = model.num_parameters()
        print(f"\n=== Training {name} ({n_params:,} params) ===", flush=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
        data_rng = random.Random(args.seed * 100 + 7)
        loop_rng = random.Random(args.seed * 100 + 99)
        t0 = time.perf_counter()
        history = []
        run_loss = run_acc = 0.0
        win = 0

        for step in range(1, args.max_steps + 1):
            model.train()
            if step <= args.max_steps // 5:
                depths = [1]
            elif step <= (2 * args.max_steps) // 5:
                depths = [1, 2]
            else:
                depths = [1, 2, 3, 4]

            t_loop = loop_rng.randint(args.total_slots, args.total_slots + 2) if is_looped else 1
            batch = sample_online_state_batch(
                data_rng,
                args.batch_size,
                depths,
                vocab,
                eval_hashes,
                args.num_regs,
                args.num_vals,
                args.total_slots,
                max_t=t_loop,
            )
            lr = cosine_lr(step - 1, args.max_steps, warmup=150, base_lr=args.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            x = batch["input_ids"].to(device)
            pos = batch["answer_pos"].to(device)
            y = batch["target_ids"].to(device)
            step_targets = batch["step_targets"].to(device)
            bi = torch.arange(x.size(0), device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x, num_loops=t_loop, return_all_steps=use_shaping)
                final_logits = out["logits"][bi, pos]
                final_loss = F.cross_entropy(final_logits, y)
                if use_shaping:
                    s_loss = sum(F.cross_entropy(out["all_logits"][t][bi, pos], step_targets[:, t]) for t in range(t_loop)) / t_loop
                    loss = (1.0 - args.shaping_weight) * final_loss + args.shaping_weight * s_loss
                else:
                    loss = final_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                acc = (final_logits.argmax(dim=-1) == y).float().mean().item()
            run_loss += loss.item()
            run_acc += acc
            win += 1

            if step % args.eval_every == 0 or step == args.max_steps:
                mon = [1] if not is_looped else [4, 8]
                vr = evaluate_loop_sweep(model, val_loader, device, max_loops=max(mon), eval_loops=mon)
                rec = {
                    "step": step,
                    "depths": depths,
                    "loss": round(run_loss / max(1, win), 4),
                    "tr_acc": round(run_acc / max(1, win), 4),
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "val": vr["by_loops"],
                }
                history.append(rec)
                vs = ", ".join(f"T={k}:{v['accuracy']:.3f}" for k, v in vr["by_loops"].items())
                print(f"[{name}] [step {step:4d}/{args.max_steps} D={depths}] loss={rec['loss']:.4f} tr_acc={rec['tr_acc']:.3f} | val_id({vs}) ({rec['elapsed_s']:.1f}s)", flush=True)
                run_loss = run_acc = 0.0
                win = 0

        id_res = evaluate_loop_sweep(model, val_loader, device, max_loops=max(sweep_loops), eval_loops=sweep_loops)
        ood_res = evaluate_loop_sweep(model, ood_loader, device, max_loops=max(sweep_loops), eval_loops=sweep_loops)
        print(f"\n--- {name} Final Results ({n_params:,} params) ---", flush=True)
        for t in sweep_loops:
            im = id_res["by_loops"][str(t)]
            om = ood_res["by_loops"][str(t)]
            print(f"  T={t:2d} | ID(1-4)={im['accuracy']:.4f} {im['by_depth']} | OOD(5-8)={om['accuracy']:.4f} {om['by_depth']}", flush=True)

        summary["models"][name] = {
            "num_parameters": n_params,
            "model_config": m_cfg.to_dict(),
            "train_seconds": round(time.perf_counter() - t0, 2),
            "history": history,
            "eval_id": id_res,
            "eval_ood": ood_res,
        }
        torch.save(model.state_dict(), out_dir / f"{name}.pt")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
