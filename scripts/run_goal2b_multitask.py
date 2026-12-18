"""Goal 2b: Unified Multi-Task Markovian Looped SLM.

Trains ONE single <0.9M parameter model simultaneously on two structurally
distinct reasoning families sharing the exact same 2-layer recurrent Core:
1. `<PTR>`   Graph Pointer Chasing (unordered directed graph traversal)
2. `<STATE>` Global State Tracking (ordered sequential SWP/CPY execution)

Compares `standard_multitask_4L` vs `looped_multitask_4L` on BOTH tasks
(ID D=1..4 and OOD D=5..8) under identical 0-leakage online streaming.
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
from torch.utils.data import DataLoader, Dataset

from looped_slm.model import LoopedTransformerLM, ModelConfig
from looped_slm.tasks.implication import collate_implication_batch
from looped_slm.tasks.pointer_chasing import _sample_pointer_example, generate_pointer_split
from looped_slm.tasks.state_tracking import StateTrackingVocab, generate_state_split, sample_state_example
from looped_slm.trainer import evaluate_loop_sweep, set_seed


class UnifiedPointerDataset(Dataset):
    """Encodes PointerExample using the shared StateTrackingVocab (<PTR> prefix)."""

    def __init__(self, examples, vocab: StateTrackingVocab, max_seq_len: int = 96):
        sep_id = vocab.stoi[vocab.SEP]
        q_id = vocab.stoi[vocab.QUERY]
        task_id = vocab.stoi[vocab.TASK_PTR]
        self.items = []
        for ex in examples:
            ids = [vocab.bos_id, task_id]
            for i, (u, v) in enumerate(ex.edges):
                if i > 0:
                    ids.append(sep_id)
                ids.append(vocab.val_id(u))
                ids.append(vocab.val_id(v))
            ids.extend([q_id, vocab.val_id(ex.src)])
            assert len(ids) <= max_seq_len
            self.items.append({"input_ids": ids, "target_id": vocab.val_id(ex.sink), "depth": ex.depth, "length": len(ids)})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class UnifiedStateDataset(Dataset):
    """Encodes StateExample using the shared StateTrackingVocab (<STATE> prefix)."""

    def __init__(self, examples, vocab: StateTrackingVocab, max_seq_len: int = 96):
        sep_id = vocab.stoi[vocab.SEP]
        q_id = vocab.stoi[vocab.QUERY]
        task_id = vocab.stoi[vocab.TASK_STATE]
        self.items = []
        for ex in examples:
            ids = [vocab.bos_id, task_id]
            for r_idx, v_idx in enumerate(ex.init_vals):
                ids.append(vocab.reg_id(r_idx))
                ids.append(vocab.val_id(v_idx))
            for op_type, ra, rb in ex.ops:
                ids.append(sep_id)
                ids.append(vocab.stoi[op_type])
                ids.append(vocab.reg_id(ra))
                ids.append(vocab.reg_id(rb))
            ids.extend([q_id, vocab.reg_id(ex.query_reg)])
            assert len(ids) <= max_seq_len
            self.items.append({"input_ids": ids, "target_id": vocab.val_id(ex.final_val), "depth": ex.depth, "length": len(ids)})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def sample_multitask_batch(
    rng: random.Random,
    batch_size: int,
    depths: list[int],
    vocab: StateTrackingVocab,
    ptr_exclude: set[str],
    state_exclude: set[str],
    max_t: int,
    fill_ptr_distractors: bool,
) -> dict[str, torch.Tensor]:
    sep_id = vocab.stoi[vocab.SEP]
    q_id = vocab.stoi[vocab.QUERY]
    ptr_tok = vocab.stoi[vocab.TASK_PTR]
    st_tok = vocab.stoi[vocab.TASK_STATE]

    items = []
    trajs = []
    half = batch_size // 2

    # Half pointer chasing
    while len(items) < half:
        d = rng.choice(depths)
        ex = _sample_pointer_example(rng, depth=d, num_nodes=16, fill_distractors=fill_ptr_distractors)
        if ex is None or ex.canonical_hash in ptr_exclude:
            continue
        nxt = {u: v for u, v in ex.edges}
        chain = [ex.src]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        step_targets = [vocab.val_id(chain[min(t, d)]) for t in range(1, max_t + 1)]

        ids = [vocab.bos_id, ptr_tok]
        for i, (u, v) in enumerate(ex.edges):
            if i > 0:
                ids.append(sep_id)
            ids.append(vocab.val_id(u))
            ids.append(vocab.val_id(v))
        ids.extend([q_id, vocab.val_id(ex.src)])
        items.append({"input_ids": ids, "target_id": vocab.val_id(ex.sink), "depth": ex.depth, "length": len(ids)})
        trajs.append(step_targets)

    # Half state tracking
    while len(items) < batch_size:
        d = rng.choice(depths)
        ex = sample_state_example(rng, depth=d, num_regs=6, num_vals=16, total_slots=8)
        if ex.canonical_hash in state_exclude:
            continue
        ids = [vocab.bos_id, st_tok]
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
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--out-dir", type=str, default="runs/goal2b_multitask")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = StateTrackingVocab(num_regs=6, num_vals=16)
    max_seq_len = 96
    col = partial(collate_implication_batch, pad_id=vocab.pad_id)

    # Fixed 0-leakage eval splits for BOTH tasks
    ptr_id = generate_pointer_split(1200, [1, 2, 3, 4], args.seed * 10 + 2, 16, fill_distractors=True)
    ptr_id_h = {e.canonical_hash for e in ptr_id}
    ptr_ood = generate_pointer_split(1200, [5, 6, 7, 8], args.seed * 10 + 3, 16, exclude_hashes=ptr_id_h, fill_distractors=True)
    ptr_excl = ptr_id_h | {e.canonical_hash for e in ptr_ood}

    st_id = generate_state_split(1200, [1, 2, 3, 4], args.seed * 10 + 4, 6, 16, total_slots=8)
    st_id_h = {e.canonical_hash for e in st_id}
    st_ood = generate_state_split(1200, [5, 6, 7, 8], args.seed * 10 + 5, 6, 16, exclude_hashes=st_id_h, total_slots=8)
    st_excl = st_id_h | {e.canonical_hash for e in st_ood}

    loaders = {
        "ptr_id": DataLoader(UnifiedPointerDataset(ptr_id, vocab, max_seq_len), batch_size=256, shuffle=False, collate_fn=col),
        "ptr_ood": DataLoader(UnifiedPointerDataset(ptr_ood, vocab, max_seq_len), batch_size=256, shuffle=False, collate_fn=col),
        "state_id": DataLoader(UnifiedStateDataset(st_id, vocab, max_seq_len), batch_size=256, shuffle=False, collate_fn=col),
        "state_ood": DataLoader(UnifiedStateDataset(st_ood, vocab, max_seq_len), batch_size=256, shuffle=False, collate_fn=col),
    }

    out_dir = Path(args.out_dir) / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"args": vars(args), "models": {}}

    conditions = [
        ("standard_multitask_4L", False, "none", False, [1]),
        ("looped_multitask_4L", True, "concat_proj", True, [4, 8, 12]),
    ]

    for name, is_looped, injection, use_shaping, sweep_loops in conditions:
        m_cfg = ModelConfig(
            vocab_size=vocab.vocab_size,
            max_seq_len=max_seq_len,
            d_model=128,
            n_heads=4,
            d_ff=352,
            n_prelude=1,
            n_core=2,
            n_coda=1,
            default_loops=8 if is_looped else 1,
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

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
        data_rng = random.Random(args.seed * 100 + 7)
        loop_rng = random.Random(args.seed * 100 + 99)
        t0 = time.perf_counter()

        for step in range(1, args.max_steps + 1):
            model.train()
            if step <= args.max_steps // 5:
                depths, fill_d = [1], False
            elif step <= (2 * args.max_steps) // 5:
                depths, fill_d = [1, 2], False
            else:
                depths, fill_d = [1, 2, 3, 4], True

            t_loop = loop_rng.randint(8, 10) if is_looped else 1
            batch = sample_multitask_batch(data_rng, args.batch_size, depths, vocab, ptr_excl, st_excl, t_loop, fill_d)
            lr = cosine_lr(step - 1, args.max_steps, warmup=150, base_lr=args.lr)
            for pg in opt.param_groups:
                pg["lr"] = lr

            x = batch["input_ids"].to(device)
            pos = batch["answer_pos"].to(device)
            y = batch["target_ids"].to(device)
            st = batch["step_targets"].to(device)
            bi = torch.arange(x.size(0), device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x, num_loops=t_loop, return_all_steps=use_shaping)
                final_logits = out["logits"][bi, pos]
                floss = F.cross_entropy(final_logits, y)
                if use_shaping:
                    sloss = sum(F.cross_entropy(out["all_logits"][t][bi, pos], st[:, t]) for t in range(t_loop)) / t_loop
                    loss = 0.5 * floss + 0.5 * sloss
                else:
                    loss = floss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % args.eval_every == 0 or step == args.max_steps:
                t_eval = 8 if is_looped else 1
                p_id = evaluate_loop_sweep(model, loaders["ptr_id"], device, t_eval, [t_eval])["by_loops"][str(t_eval)]["accuracy"]
                s_id = evaluate_loop_sweep(model, loaders["state_id"], device, t_eval, [t_eval])["by_loops"][str(t_eval)]["accuracy"]
                print(
                    f"[{name}] [step {step:4d}/{args.max_steps} D={depths}] "
                    f"ptr_id={p_id:.3f} state_id={s_id:.3f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

        eval_res = {}
        print(f"\n--- {name} Final Multi-Task Results ({n_params:,} params) ---", flush=True)
        for k, ldr in loaders.items():
            res = evaluate_loop_sweep(model, ldr, device, max(sweep_loops), sweep_loops)
            eval_res[k] = res
            line = " | ".join(f"T={t}:{res['by_loops'][str(t)]['accuracy']:.4f}" for t in sweep_loops)
            print(f"  {k:10s}: {line}", flush=True)

        summary["models"][name] = {
            "num_parameters": n_params,
            "model_config": m_cfg.to_dict(),
            "train_seconds": round(time.perf_counter() - t0, 2),
            "eval": eval_res,
        }
        torch.save(model.state_dict(), out_dir / f"{name}.pt")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
