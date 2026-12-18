"""Phase 1 Experiment: Multi-Hop Pointer Chasing — Standard vs Looped SLM.

Tests whether a Looped Transformer with the SAME parameter count as a shallow
Standard Transformer can:
1. Achieve higher ID accuracy on multi-hop pointer chasing (D=1..4)
2. Extrapolate to UNSEEN deeper chains (OOD D=5..8) by increasing test-time
   loop iterations T_test beyond training depth T_train!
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
from looped_slm.tasks.implication import collate_implication_batch
from looped_slm.tasks.pointer_chasing import (
    PointerDataset,
    PointerVocab,
    generate_pointer_split,
    verify_disjoint_pointer_splits,
)
from looped_slm.trainer import TrainConfig, evaluate_loop_sweep, set_seed, train_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 Pointer Chasing: Standard vs Looped SLM")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=352)
    p.add_argument("--num-nodes", type=int, default=16)
    p.add_argument("--train-size", type=int, default=30000)
    p.add_argument("--val-size", type=int, default=1600)
    p.add_argument("--ood-size", type=int, default=1600)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--train-loops-min", type=int, default=4)
    p.add_argument("--train-loops-max", type=int, default=8)
    p.add_argument("--injection", type=str, default="concat_proj", choices=["none", "add", "gated", "concat_proj"])
    p.add_argument("--out-dir", type=str, default="runs/phase1_pointer_v2")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    t0 = time.perf_counter()
    train_ex = generate_pointer_split(args.train_size, depths=[1, 2, 3, 4], seed=args.seed * 10 + 1, num_nodes=args.num_nodes)
    tr_h = {e.canonical_hash for e in train_ex}
    val_ex = generate_pointer_split(args.val_size, depths=[1, 2, 3, 4], seed=args.seed * 10 + 2, num_nodes=args.num_nodes, exclude_hashes=tr_h)
    va_h = {e.canonical_hash for e in val_ex}
    ood_ex = generate_pointer_split(args.ood_size, depths=[5, 6, 7, 8], seed=args.seed * 10 + 3, num_nodes=args.num_nodes, exclude_hashes=tr_h | va_h)
    splits = verify_disjoint_pointer_splits(train=train_ex, val_id=val_ex, test_ood=ood_ex)
    print(f"Generated disjoint splits in {time.perf_counter() - t0:.2f}s: {splits}", flush=True)

    vocab = PointerVocab(num_nodes=args.num_nodes)
    max_seq_len = 96
    train_ds = PointerDataset(train_ex, vocab=vocab, max_seq_len=max_seq_len)
    val_ds = PointerDataset(val_ex, vocab=vocab, max_seq_len=max_seq_len)
    ood_ds = PointerDataset(ood_ex, vocab=vocab, max_seq_len=max_seq_len)

    collate = partial(collate_implication_batch, pad_id=vocab.pad_id)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=g)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, collate_fn=collate)
    ood_loader = DataLoader(ood_ds, batch_size=256, shuffle=False, collate_fn=collate)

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
                is_causal=False,
                pad_id=vocab.pad_id,
            ),
            TrainConfig(
                seed=args.seed,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=0.01,
                max_steps=args.max_steps,
                warmup_steps=200,
                eval_every=args.eval_every,
                train_loops_min=1,
                train_loops_max=1,
                deep_supervision=False,
            ),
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
                is_causal=False,
                pad_id=vocab.pad_id,
            ),
            TrainConfig(
                seed=args.seed,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=0.01,
                max_steps=args.max_steps,
                warmup_steps=200,
                eval_every=args.eval_every,
                train_loops_min=args.train_loops_min,
                train_loops_max=args.train_loops_max,
                deep_supervision=False,
            ),
            [1, 2, 4, 6, 8, 12, 16, 24],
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
                is_causal=False,
                pad_id=vocab.pad_id,
            ),
            TrainConfig(
                seed=args.seed,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=0.01,
                max_steps=args.max_steps,
                warmup_steps=200,
                eval_every=args.eval_every,
                train_loops_min=1,
                train_loops_max=1,
                deep_supervision=False,
            ),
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

    for name, m_cfg, t_cfg, sweep_loops in conditions:
        set_seed(args.seed)
        model = LoopedTransformerLM(m_cfg)
        n_params = model.num_parameters()
        print(f"\n=== Training {name} ({n_params:,} params) ===", flush=True)

        val_monitor = [1] if len(sweep_loops) == 1 else [4, 6, 8]
        train_res = train_model(
            model,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=t_cfg,
            device=device,
            val_eval_loops=val_monitor,
            log_prefix=f"[{name}] ",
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
