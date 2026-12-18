"""Phase 1 Experiment (Online Streaming + Curriculum): Multi-Hop Pointer Chasing.

Key methodological improvements from initial diagnostics:
1. Online streaming batches (freshly sampled every step, hash-excluded from
   val_id & test_ood) -> eliminates dataset memorization completely.
2. Identical 3-stage depth curriculum for ALL compared models:
      - Stage 1 (steps    1.. 600): D in [1]
      - Stage 2 (steps  601..1200): D in [1, 2]
      - Stage 3 (steps 1201..3000): D in [1, 2, 3, 4]
3. Final-step supervision with random loop depth T_train ~ Uniform(4, 8) for
   Looped-SLM, encouraging fixed-point (idempotent) latent iteration.
4. Evaluates ID (D=1..4) and OOD Depth Generalization (D=5..8) across
   T_test in [1, 2, 3, 4, 6, 8, 12, 16, 24].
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
from looped_slm.tasks.pointer_chasing import (
    PointerDataset,
    PointerVocab,
    _sample_pointer_example,
    generate_pointer_split,
    verify_disjoint_pointer_splits,
)
from looped_slm.trainer import evaluate_loop_sweep, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 Pointer Chasing (Online Streaming + Curriculum)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=352)
    p.add_argument("--num-nodes", type=int, default=16)
    p.add_argument("--val-size", type=int, default=1600)
    p.add_argument("--ood-size", type=int, default=1600)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=600)
    p.add_argument("--train-loops-min", type=int, default=4)
    p.add_argument("--train-loops-max", type=int, default=8)
    p.add_argument("--injection", type=str, default="concat_proj", choices=["none", "add", "gated", "concat_proj"])
    p.add_argument("--out-dir", type=str, default="runs/phase1_pointer_curriculum")
    return p.parse_args()


def sample_online_batch(
    rng: random.Random,
    batch_size: int,
    depths: list[int],
    vocab: PointerVocab,
    exclude_hashes: set[str],
    num_nodes: int,
) -> dict[str, torch.Tensor]:
    sep_id = vocab.stoi[vocab.SEP]
    q_id = vocab.stoi[vocab.QUERY]
    items = []
    while len(items) < batch_size:
        d = rng.choice(depths)
        ex = _sample_pointer_example(rng, depth=d, num_nodes=num_nodes)
        if ex is None or ex.canonical_hash in exclude_hashes:
            continue
        ids = [vocab.bos_id]
        for i, (u, v) in enumerate(ex.edges):
            if i > 0:
                ids.append(sep_id)
            ids.append(vocab.node_id(u))
            ids.append(vocab.node_id(v))
        ids.extend([q_id, vocab.node_id(ex.src)])
        items.append({"input_ids": ids, "target_id": vocab.node_id(ex.sink), "depth": ex.depth, "length": len(ids)})
    return collate_implication_batch(items, pad_id=vocab.pad_id)


def curriculum_stage(step: int, max_steps: int, is_looped: bool, lmin: int, lmax: int) -> tuple[list[int], int, int]:
    if step <= max_steps // 5:
        return [1], (1 if is_looped else 1), (2 if is_looped else 1)
    if step <= (2 * max_steps) // 5:
        return [1, 2], (2 if is_looped else 1), (4 if is_looped else 1)
    return [1, 2, 3, 4], lmin, lmax


def cosine_lr(step: int, max_steps: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, max_steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p))))


def train_online(
    model: LoopedTransformerLM,
    vocab: PointerVocab,
    val_loader: DataLoader,
    exclude_hashes: set[str],
    args: argparse.Namespace,
    loops_min: int,
    loops_max: int,
    val_monitor: list[int],
    device: torch.device,
    log_prefix: str,
) -> dict:
    set_seed(args.seed)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    data_rng = random.Random(args.seed * 100 + 7)
    loop_rng = random.Random(args.seed * 100 + 99)

    t0 = time.perf_counter()
    history = []
    run_loss = 0.0
    run_acc = 0.0
    win = 0

    is_looped = loops_max > 1
    for step in range(1, args.max_steps + 1):
        model.train()
        depths, cur_lmin, cur_lmax = curriculum_stage(step, args.max_steps, is_looped, loops_min, loops_max)
        batch = sample_online_batch(data_rng, args.batch_size, depths, vocab, exclude_hashes, args.num_nodes)

        lr = cosine_lr(step - 1, args.max_steps, warmup=150, base_lr=args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x = batch["input_ids"].to(device)
        pos = batch["answer_pos"].to(device)
        y = batch["target_ids"].to(device)
        bi = torch.arange(x.size(0), device=device)
        t_loop = loop_rng.randint(cur_lmin, cur_lmax)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x, num_loops=t_loop)["logits"][bi, pos]
            loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == y).float().mean().item()
        run_loss += loss.item()
        run_acc += acc
        win += 1

        if step % args.eval_every == 0 or step == args.max_steps:
            val_res = evaluate_loop_sweep(
                model, val_loader, device=device, max_loops=max(val_monitor), eval_loops=val_monitor
            )
            rec = {
                "step": step,
                "stage_depths": depths,
                "train_loss": round(run_loss / max(1, win), 4),
                "train_acc": round(run_acc / max(1, win), 4),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "val": val_res["by_loops"],
            }
            history.append(rec)
            vs = ", ".join(f"T={k}:{v['accuracy']:.3f}" for k, v in val_res["by_loops"].items())
            print(
                f"{log_prefix}[step {step:4d}/{args.max_steps} D={depths}] "
                f"loss={rec['train_loss']:.4f} tr_acc={rec['train_acc']:.3f} | val_id({vs}) ({rec['elapsed_s']:.1f}s)",
                flush=True,
            )
            run_loss = 0.0
            run_acc = 0.0
            win = 0

    return {"train_seconds": round(time.perf_counter() - t0, 2), "history": history}


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    val_ex = generate_pointer_split(args.val_size, depths=[1, 2, 3, 4], seed=args.seed * 10 + 2, num_nodes=args.num_nodes)
    va_h = {e.canonical_hash for e in val_ex}
    ood_ex = generate_pointer_split(args.ood_size, depths=[5, 6, 7, 8], seed=args.seed * 10 + 3, num_nodes=args.num_nodes, exclude_hashes=va_h)
    splits = verify_disjoint_pointer_splits(val_id=val_ex, test_ood=ood_ex)
    eval_hashes = va_h | {e.canonical_hash for e in ood_ex}
    print(f"Fixed eval splits (0-leakage excluded from online stream): {splits}", flush=True)

    vocab = PointerVocab(num_nodes=args.num_nodes)
    max_seq_len = 96
    collate = partial(collate_implication_batch, pad_id=vocab.pad_id)
    val_loader = DataLoader(PointerDataset(val_ex, vocab, max_seq_len), batch_size=256, shuffle=False, collate_fn=collate)
    ood_loader = DataLoader(PointerDataset(ood_ex, vocab, max_seq_len), batch_size=256, shuffle=False, collate_fn=collate)

    conditions = [
        (
            "standard_param_4L",
            ModelConfig(
                vocab_size=vocab.vocab_size,
                max_seq_len=max_seq_len,
                d_model=args.d_model,
                n_heads=args.n_heads,
                d_ff=args.d_ff,
                n_prelude=1,
                n_core=2,
                n_coda=1,
                default_loops=1,
                injection="none",
                pos_encoding="learned",
                tie_embeddings=False,
                is_causal=False,
                pad_id=vocab.pad_id,
            ),
            1,
            1,
            [1],
        ),
        (
            "looped_slm_4L",
            ModelConfig(
                vocab_size=vocab.vocab_size,
                max_seq_len=max_seq_len,
                d_model=args.d_model,
                n_heads=args.n_heads,
                d_ff=args.d_ff,
                n_prelude=1,
                n_core=2,
                n_coda=1,
                default_loops=args.train_loops_max,
                injection=args.injection,
                pos_encoding="learned",
                tie_embeddings=False,
                is_causal=False,
                pad_id=vocab.pad_id,
            ),
            args.train_loops_min,
            args.train_loops_max,
            [1, 2, 3, 4, 6, 8, 12, 16, 24],
        ),
        (
            "standard_flops_10L",
            ModelConfig(
                vocab_size=vocab.vocab_size,
                max_seq_len=max_seq_len,
                d_model=args.d_model,
                n_heads=args.n_heads,
                d_ff=args.d_ff,
                n_prelude=1,
                n_core=8,
                n_coda=1,
                default_loops=1,
                injection="none",
                pos_encoding="learned",
                tie_embeddings=False,
                is_causal=False,
                pad_id=vocab.pad_id,
            ),
            1,
            1,
            [1],
        ),
    ]

    out_dir = Path(args.out_dir) / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "args": vars(args),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "splits": splits,
        "models": {},
    }

    for name, m_cfg, lmin, lmax, sweep_loops in conditions:
        set_seed(args.seed)
        model = LoopedTransformerLM(m_cfg)
        n_params = model.num_parameters()
        print(f"\n=== Training {name} ({n_params:,} params) ===", flush=True)

        val_monitor = [1] if len(sweep_loops) == 1 else [4, 6, 8]
        train_res = train_online(
            model, vocab, val_loader, eval_hashes, args, lmin, lmax, val_monitor, device, log_prefix=f"[{name}] "
        )

        id_res = evaluate_loop_sweep(model, val_loader, device=device, max_loops=max(sweep_loops), eval_loops=sweep_loops)
        ood_res = evaluate_loop_sweep(model, ood_loader, device=device, max_loops=max(sweep_loops), eval_loops=sweep_loops)

        print(f"\n--- {name} Final Results ({n_params:,} params) ---", flush=True)
        for t in sweep_loops:
            id_m = id_res["by_loops"][str(t)]
            ood_m = ood_res["by_loops"][str(t)]
            print(
                f"  T={t:2d} | ID(D=1..4)={id_m['accuracy']:.4f} {id_m['by_depth']} "
                f"| OOD(D=5..8)={ood_m['accuracy']:.4f} {ood_m['by_depth']}",
                flush=True,
            )

        summary["models"][name] = {
            "num_parameters": n_params,
            "model_config": m_cfg.to_dict(),
            "train": train_res,
            "eval_id": id_res,
            "eval_ood": ood_res,
        }
        torch.save(model.state_dict(), out_dir / f"{name}.pt")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved complete results to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
