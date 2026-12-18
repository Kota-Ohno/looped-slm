"""Goal 1 Meta-Interventions: Breaking the OOD Depth Extrapolation Ceiling.

Directly tests two mechanistic interventions derived from Latent Logit Lens:
1. `looped_rpe`: Randomized Positional Offset (eliminates untrained OOD pos_emb
   indices and enforces shift-invariant edge matching) + end-only loss.
2. `looped_latent_shaping`: Randomized Positional Offset + Latent Trajectory
   Shaping (steers intermediate loop states h_t to decode chain[min(t, D)] on
   training depths D=1..4, sculpting an exact 1-hop-per-loop + sink-absorbing
   fixed-point vector field — still ZERO CoT tokens at test time!).

Evaluates on:
- ID:          D in [1, 4]
- OOD:         D in [5, 8]
- Extreme OOD: D in [9, 12] (3x deeper than max training depth!)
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
    p = argparse.ArgumentParser(description="Goal 1 Meta-Interventions on Looped SLM")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=352)
    p.add_argument("--num-nodes", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=800)
    p.add_argument("--max-pos-offset", type=int, default=24)
    p.add_argument("--shaping-weight", type=float, default=0.5)
    p.add_argument("--pos-encoding", type=str, default="learned", choices=["learned", "sinusoidal", "rope"])
    p.add_argument("--fill-distractors", action="store_true", default=False)
    p.add_argument("--loop-norm", action="store_true", default=False)
    p.add_argument("--models", nargs="+", default=["looped_rpe", "looped_latent_shaping"])
    p.add_argument("--out-dir", type=str, default="runs/goal1_interventions")
    return p.parse_args()


def sample_online_batch_with_trajectory(
    rng: random.Random,
    batch_size: int,
    depths: list[int],
    vocab: PointerVocab,
    exclude_hashes: set[str],
    num_nodes: int,
    max_t: int,
    fill_distractors: bool = False,
) -> dict[str, torch.Tensor]:
    """Sample fresh graphs and also return exact hop trajectory targets [1..max_t]."""
    sep_id = vocab.stoi[vocab.SEP]
    q_id = vocab.stoi[vocab.QUERY]
    items = []
    trajs = []
    while len(items) < batch_size:
        d = rng.choice(depths)
        ex = _sample_pointer_example(rng, depth=d, num_nodes=num_nodes, fill_distractors=fill_distractors)
        if ex is None or ex.canonical_hash in exclude_hashes:
            continue
        # Reconstruct exact hop sequence: chain[0]=src, chain[1]=1-hop, ..., chain[d]=sink
        nxt = {u: v for u, v in ex.edges}
        chain = [ex.src]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        # Target at loop step t (1-indexed): chain[min(t, d)]
        step_targets = [vocab.node_id(chain[min(t, d)]) for t in range(1, max_t + 1)]

        ids = [vocab.bos_id]
        for i, (u, v) in enumerate(ex.edges):
            if i > 0:
                ids.append(sep_id)
            ids.append(vocab.node_id(u))
            ids.append(vocab.node_id(v))
        ids.extend([q_id, vocab.node_id(ex.src)])
        items.append({"input_ids": ids, "target_id": vocab.node_id(ex.sink), "depth": ex.depth, "length": len(ids)})
        trajs.append(step_targets)

    batch = collate_implication_batch(items, pad_id=vocab.pad_id)
    batch["step_targets"] = torch.tensor(trajs, dtype=torch.long)  # (B, max_t)
    return batch


def cosine_lr(step: int, max_steps: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, max_steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p))))


def train_intervention(
    name: str,
    model: LoopedTransformerLM,
    vocab: PointerVocab,
    val_loader: DataLoader,
    exclude_hashes: set[str],
    args: argparse.Namespace,
    use_latent_shaping: bool,
    device: torch.device,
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
    max_t = 8

    for step in range(1, args.max_steps + 1):
        model.train()
        # 3-stage depth, loop, and distractor curriculum:
        # Lock in 1-hop & 2-hop circuits first with moderate distractors, then
        # fill remaining nodes in Stage 3 so pos_emb covers 100% of OOD D=5..8 lengths.
        if step <= args.max_steps // 5:
            depths, lmin, lmax, fill_d = [1], 1, 2, False
        elif step <= (2 * args.max_steps) // 5:
            depths, lmin, lmax, fill_d = [1, 2], 2, 4, False
        else:
            depths, lmin, lmax, fill_d = [1, 2, 3, 4], 4, max_t, args.fill_distractors

        t_loop = loop_rng.randint(lmin, lmax)
        # Preserve mod-3 edge-pair alignment (u v ;) while training all higher pos_emb slots!
        pos_offset = 3 * loop_rng.randint(0, args.max_pos_offset // 3) if args.max_pos_offset >= 3 else 0
        batch = sample_online_batch_with_trajectory(
            data_rng,
            args.batch_size,
            depths,
            vocab,
            exclude_hashes,
            args.num_nodes,
            max_t=t_loop,
            fill_distractors=fill_d,
        )

        lr = cosine_lr(step - 1, args.max_steps, warmup=150, base_lr=args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x = batch["input_ids"].to(device)
        pos = batch["answer_pos"].to(device)
        y = batch["target_ids"].to(device)
        step_targets = batch["step_targets"].to(device)  # (B, t_loop)
        bi = torch.arange(x.size(0), device=device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(
                x,
                num_loops=t_loop,
                return_all_steps=use_latent_shaping,
                pos_offset=pos_offset,
            )
            final_logits = out["logits"][bi, pos]
            final_loss = F.cross_entropy(final_logits, y)
            if use_latent_shaping:
                # Steer every intermediate loop step t to decode chain[min(t, D)]
                step_losses = [
                    F.cross_entropy(out["all_logits"][t][bi, pos], step_targets[:, t])
                    for t in range(t_loop)
                ]
                shaping_loss = sum(step_losses) / len(step_losses)
                loss = (1.0 - args.shaping_weight) * final_loss + args.shaping_weight * shaping_loss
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
            val_res = evaluate_loop_sweep(model, val_loader, device=device, max_loops=8, eval_loops=[4, 8])
            rec = {
                "step": step,
                "depths": depths,
                "train_loss": round(run_loss / max(1, win), 4),
                "train_acc": round(run_acc / max(1, win), 4),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "val": val_res["by_loops"],
            }
            history.append(rec)
            vs = ", ".join(f"T={k}:{v['accuracy']:.3f}" for k, v in val_res["by_loops"].items())
            print(
                f"[{name}] [step {step:4d}/{args.max_steps} D={depths}] "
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

    # 20 nodes allows clean chains up to D=12 plus distractor chains!
    val_ex = generate_pointer_split(
        1600, depths=[1, 2, 3, 4], seed=args.seed * 10 + 2, num_nodes=args.num_nodes, fill_distractors=args.fill_distractors
    )
    va_h = {e.canonical_hash for e in val_ex}
    ood_ex = generate_pointer_split(
        1600,
        depths=[5, 6, 7, 8],
        seed=args.seed * 10 + 3,
        num_nodes=args.num_nodes,
        exclude_hashes=va_h,
        fill_distractors=args.fill_distractors,
    )
    ood_h = {e.canonical_hash for e in ood_ex}
    ext_ex = generate_pointer_split(
        1200,
        depths=[9, 10, 11, 12],
        seed=args.seed * 10 + 4,
        num_nodes=args.num_nodes,
        exclude_hashes=va_h | ood_h,
        fill_distractors=args.fill_distractors,
    )
    splits = verify_disjoint_pointer_splits(val_id=val_ex, test_ood=ood_ex, test_extreme_ood=ext_ex)
    eval_hashes = va_h | ood_h | {e.canonical_hash for e in ext_ex}
    print(f"Fixed 0-leakage eval splits: {splits}", flush=True)

    vocab = PointerVocab(num_nodes=args.num_nodes)
    max_seq_len = 128
    collate = partial(collate_implication_batch, pad_id=vocab.pad_id)
    val_loader = DataLoader(PointerDataset(val_ex, vocab, max_seq_len), batch_size=256, shuffle=False, collate_fn=collate)
    ood_loader = DataLoader(PointerDataset(ood_ex, vocab, max_seq_len), batch_size=256, shuffle=False, collate_fn=collate)
    ext_loader = DataLoader(PointerDataset(ext_ex, vocab, max_seq_len), batch_size=256, shuffle=False, collate_fn=collate)

    sweep_loops = [1, 2, 4, 6, 8, 12, 16, 24]
    out_dir = Path(args.out_dir) / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {
            "args": vars(args),
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "splits": splits,
            "models": {},
        }
    )

    for name in args.models:
        use_shaping = name == "looped_latent_shaping"
        m_cfg = ModelConfig(
            vocab_size=vocab.vocab_size,
            max_seq_len=max_seq_len,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            n_prelude=1,
            n_core=2,
            n_coda=1,
            default_loops=8,
            injection="concat_proj",
            pos_encoding=args.pos_encoding,
            tie_embeddings=False,
            is_causal=False,
            pad_id=vocab.pad_id,
            loop_norm=args.loop_norm,
        )
        set_seed(args.seed)
        model = LoopedTransformerLM(m_cfg)
        n_params = model.num_parameters()
        print(f"\n=== Training {name} ({n_params:,} params, shaping={use_shaping}) ===", flush=True)

        tr_res = train_intervention(name, model, vocab, val_loader, eval_hashes, args, use_shaping, device)
        id_res = evaluate_loop_sweep(model, val_loader, device=device, max_loops=max(sweep_loops), eval_loops=sweep_loops)
        ood_res = evaluate_loop_sweep(model, ood_loader, device=device, max_loops=max(sweep_loops), eval_loops=sweep_loops)
        ext_res = evaluate_loop_sweep(model, ext_loader, device=device, max_loops=max(sweep_loops), eval_loops=sweep_loops)

        print(f"\n--- {name} Final Results ({n_params:,} params) ---", flush=True)
        for t in sweep_loops:
            im = id_res["by_loops"][str(t)]
            om = ood_res["by_loops"][str(t)]
            em = ext_res["by_loops"][str(t)]
            print(
                f"  T={t:2d} | ID(1-4)={im['accuracy']:.4f} | OOD(5-8)={om['accuracy']:.4f} {om['by_depth']} "
                f"| EXT(9-12)={em['accuracy']:.4f} {em['by_depth']}",
                flush=True,
            )

        summary["models"][name] = {
            "num_parameters": n_params,
            "model_config": m_cfg.to_dict(),
            "train": tr_res,
            "eval_id": id_res,
            "eval_ood": ood_res,
            "eval_extreme_ood": ext_res,
        }
        torch.save(model.state_dict(), out_dir / f"{name}.pt")
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved results to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
