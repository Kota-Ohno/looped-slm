"""Phase 1 Experiment: Task A (Multi-Hop Implication) — Standard vs Looped SLM.

Compares under identical data, tokenizer, optimizer, and training steps:
1. Standard-Param: 6 distinct layers (~same parameter count as Looped-SLM)
2. Looped-SLM:     Prelude(2) + Core(2, shared x T) + Coda(2) + Input Injection
3. Standard-FLOPs: 14 distinct layers (optional, matched to T=5 compute budget)

Evaluates both In-Distribution (D in [1, 4]) and Out-of-Distribution Depth
Generalization (D in [5, 8]) across test-time loop counts T_test in [1..24].
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from looped_slm.model import LoopedTransformerLM, ModelConfig
from looped_slm.tasks.implication import (
    ImplicationDataset,
    ImplicationVocab,
    collate_implication_batch,
    generate_implication_split,
    verify_disjoint_splits,
)
from looped_slm.trainer import TrainConfig, evaluate_loop_sweep, set_seed, train_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 Task A: Standard vs Looped SLM")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=688)
    p.add_argument("--num-nodes", type=int, default=24)
    p.add_argument("--train-size", type=int, default=20000)
    p.add_argument("--val-size", type=int, default=1600)
    p.add_argument("--ood-size", type=int, default=1600)
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--train-loops-min", type=int, default=2)
    p.add_argument("--train-loops-max", type=int, default=8)
    p.add_argument("--injection", type=str, default="concat_proj", choices=["none", "add", "gated", "concat_proj"])
    p.add_argument("--deep-supervision", action="store_true", default=True)
    p.add_argument("--no-deep-supervision", dest="deep_supervision", action="store_false")
    p.add_argument("--bidirectional", action="store_true", default=False)
    p.add_argument("--n-prelude", type=int, default=1)
    p.add_argument("--n-core", type=int, default=2)
    p.add_argument("--n-coda", type=int, default=1)
    p.add_argument("--include-flops-baseline", action="store_true", default=True)
    p.add_argument("--out-dir", type=str, default="runs/phase1_implication")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    # 1. Generate strictly disjoint splits
    t0 = time.perf_counter()
    train_ex = generate_implication_split(
        num_examples=args.train_size,
        depths=[1, 2, 3, 4],
        seed=args.seed * 10 + 1,
        num_nodes=args.num_nodes,
        distractor_range=(4, 10),
    )
    train_hashes = {e.canonical_hash for e in train_ex}
    val_id_ex = generate_implication_split(
        num_examples=args.val_size,
        depths=[1, 2, 3, 4],
        seed=args.seed * 10 + 2,
        num_nodes=args.num_nodes,
        distractor_range=(4, 10),
        exclude_hashes=train_hashes,
    )
    val_hashes = {e.canonical_hash for e in val_id_ex}
    test_ood_ex = generate_implication_split(
        num_examples=args.ood_size,
        depths=[5, 6, 7, 8],
        seed=args.seed * 10 + 3,
        num_nodes=args.num_nodes,
        distractor_range=(4, 10),
        exclude_hashes=train_hashes | val_hashes,
    )
    split_counts = verify_disjoint_splits(train=train_ex, val_id=val_id_ex, test_ood=test_ood_ex)
    print(f"Generated disjoint splits in {time.perf_counter() - t0:.2f}s: {split_counts}", flush=True)

    vocab = ImplicationVocab(num_nodes=args.num_nodes)
    max_seq_len = 128
    train_ds = ImplicationDataset(train_ex, vocab=vocab, max_seq_len=max_seq_len)
    val_ds = ImplicationDataset(val_id_ex, vocab=vocab, max_seq_len=max_seq_len)
    ood_ds = ImplicationDataset(test_ood_ex, vocab=vocab, max_seq_len=max_seq_len)

    collate = partial(collate_implication_batch, pad_id=vocab.pad_id)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=g)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, collate_fn=collate)
    ood_loader = DataLoader(ood_ds, batch_size=128, shuffle=False, collate_fn=collate)

    # 2. Define model conditions
    is_causal = not args.bidirectional
    conditions = [
        (
            "standard_param",
            ModelConfig(
                vocab_size=vocab.vocab_size,
                max_seq_len=max_seq_len,
                d_model=args.d_model,
                n_heads=args.n_heads,
                d_ff=args.d_ff,
                n_prelude=args.n_prelude,
                n_core=args.n_core,
                n_coda=args.n_coda,
                default_loops=1,
                injection="none",
                is_causal=is_causal,
                pad_id=vocab.pad_id,
            ),
            TrainConfig(
                seed=args.seed,
                batch_size=args.batch_size,
                lr=args.lr,
                max_steps=args.max_steps,
                eval_every=args.eval_every,
                train_loops_min=1,
                train_loops_max=1,
                deep_supervision=False,
            ),
            [1],
        ),
        (
            "looped_slm",
            ModelConfig(
                vocab_size=vocab.vocab_size,
                max_seq_len=max_seq_len,
                d_model=args.d_model,
                n_heads=args.n_heads,
                d_ff=args.d_ff,
                n_prelude=args.n_prelude,
                n_core=args.n_core,
                n_coda=args.n_coda,
                default_loops=args.train_loops_max,
                injection=args.injection,
                is_causal=is_causal,
                pad_id=vocab.pad_id,
            ),
            TrainConfig(
                seed=args.seed,
                batch_size=args.batch_size,
                lr=args.lr,
                max_steps=args.max_steps,
                eval_every=args.eval_every,
                train_loops_min=args.train_loops_min,
                train_loops_max=args.train_loops_max,
                deep_supervision=args.deep_supervision,
            ),
            [1, 2, 4, 6, 8, 12, 16, 24],
        ),
    ]

    if args.include_flops_baseline:
        # Matched to ~mean training loops (T=5 -> n_prelude + n_core*5 + n_coda)
        mean_t = (args.train_loops_min + args.train_loops_max) // 2
        conditions.append(
            (
                "standard_flops",
                ModelConfig(
                    vocab_size=vocab.vocab_size,
                    max_seq_len=max_seq_len,
                    d_model=args.d_model,
                    n_heads=args.n_heads,
                    d_ff=args.d_ff,
                    n_prelude=args.n_prelude,
                    n_core=args.n_core * mean_t,
                    n_coda=args.n_coda,
                    default_loops=1,
                    injection="none",
                    is_causal=is_causal,
                    pad_id=vocab.pad_id,
                ),
                TrainConfig(
                    seed=args.seed,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    max_steps=args.max_steps,
                    eval_every=args.eval_every,
                    train_loops_min=1,
                    train_loops_max=1,
                    deep_supervision=False,
                ),
                [1],
            )
        )

    out_dir = Path(args.out_dir) / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "args": vars(args),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "splits": split_counts,
        "models": {},
    }

    for name, m_cfg, t_cfg, sweep_loops in conditions:
        set_seed(args.seed)
        model = LoopedTransformerLM(m_cfg)
        n_params = model.num_parameters()
        print(f"\n=== Training {name} ({n_params:,} params) ===", flush=True)

        val_monitor_loops = [1] if len(sweep_loops) == 1 else [2, 4, 8]
        train_res = train_model(
            model,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=t_cfg,
            device=device,
            val_eval_loops=val_monitor_loops,
            log_prefix=f"[{name}] ",
        )

        # Final evaluation on ID and OOD across full sweep_loops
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
            "train_config": t_cfg.to_dict(),
            "train": train_res,
            "eval_id": id_res,
            "eval_ood": ood_res,
        }

        torch.save(model.state_dict(), out_dir / f"{name}.pt")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved complete results to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
