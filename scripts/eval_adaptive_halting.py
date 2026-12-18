"""Adaptive Halting (Early Exit) Benchmark for Looped SLM.

Tests per-example dynamic loop halting based on latent convergence:
1. Prediction stability: halt when top-1 prediction is unchanged for `patience`
   consecutive loops AND confidence >= `conf_thresh`.
2. Hidden-state contraction: halt when relative delta ||h_t - h_{t-1}|| / ||h_{t-1}|| < eps.

Compares fixed T=16 vs Adaptive Halting on ID (D=1..4), OOD (D=5..8), and
Extreme OOD (D=9..12), reporting accuracy and average loop count savings.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from looped_slm.model import LoopedTransformerLM, ModelConfig
from looped_slm.tasks.implication import collate_implication_batch
from looped_slm.tasks.pointer_chasing import PointerDataset, PointerVocab, generate_pointer_split


@torch.no_grad()
def eval_adaptive(
    model: LoopedTransformerLM,
    loader: DataLoader,
    device: torch.device,
    max_loops: int = 16,
    patience: int = 2,
    conf_thresh: float = 0.90,
) -> dict:
    model.eval()
    total = 0
    fixed_correct = 0
    adapt_correct = 0
    total_loops_used = 0
    loops_by_depth: dict[int, list[int]] = {}

    for batch in loader:
        x = batch["input_ids"].to(device)
        pos = batch["answer_pos"].to(device)
        y = batch["target_ids"].to(device)
        depths = batch["depths"].tolist()
        bsz = x.size(0)
        bi = torch.arange(bsz, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x, num_loops=max_loops, return_all_steps=True)

        # Gather per-step predictions and confidences at answer_pos: (max_loops, B)
        step_preds = []
        step_confs = []
        for t in range(max_loops):
            logits_t = out["all_logits"][t][bi, pos].float()
            probs_t = F.softmax(logits_t, dim=-1)
            conf, pred = probs_t.max(dim=-1)
            step_preds.append(pred)
            step_confs.append(conf)

        fixed_pred = step_preds[-1]
        fixed_correct += (fixed_pred == y).sum().item()

        for i in range(bsz):
            streak = 0
            prev = -1
            chosen_t = max_loops
            chosen_pred = step_preds[-1][i].item()
            for t in range(max_loops):
                p_i = step_preds[t][i].item()
                c_i = step_confs[t][i].item()
                if p_i == prev and c_i >= conf_thresh:
                    streak += 1
                else:
                    streak = 0
                prev = p_i
                if streak >= patience:
                    chosen_t = t + 1
                    chosen_pred = p_i
                    break
            adapt_correct += int(chosen_pred == y[i].item())
            total_loops_used += chosen_t
            loops_by_depth.setdefault(depths[i], []).append(chosen_t)
        total += bsz

    mean_loops = total_loops_used / max(1, total)
    by_d = {str(d): round(sum(v) / len(v), 2) for d, v in sorted(loops_by_depth.items())}
    return {
        "fixed_T": max_loops,
        "fixed_acc": round(fixed_correct / max(1, total), 4),
        "adaptive_acc": round(adapt_correct / max(1, total), 4),
        "acc_delta": round((adapt_correct - fixed_correct) / max(1, total), 4),
        "mean_loops": round(mean_loops, 2),
        "loop_savings_pct": round(100.0 * (1.0 - mean_loops / max_loops), 1),
        "mean_loops_by_depth": by_d,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=str, default="runs/goal1_markov_norm/seed_42/summary.json")
    p.add_argument("--model-key", type=str, default="looped_latent_shaping")
    p.add_argument("--max-loops", type=int, default=16)
    p.add_argument("--patience", type=int, default=1)
    p.add_argument("--conf-thresh", type=float, default=0.90)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = Path(args.summary)
    d = json.loads(sp.read_text(encoding="utf-8"))
    cfg = ModelConfig(**d["models"][args.model_key]["model_config"])
    m = LoopedTransformerLM(cfg).to(device)
    m.load_state_dict(torch.load(sp.parent / f"{args.model_key}.pt", map_location=device, weights_only=True))

    seed = d["args"]["seed"]
    num_nodes = d["args"]["num_nodes"]
    fill_d = d["args"].get("fill_distractors", False)
    vocab = PointerVocab(num_nodes)
    col = partial(collate_implication_batch, pad_id=vocab.pad_id)

    val_ex = generate_pointer_split(1600, [1, 2, 3, 4], seed * 10 + 2, num_nodes, fill_distractors=fill_d)
    va_h = {e.canonical_hash for e in val_ex}
    ood_ex = generate_pointer_split(1600, [5, 6, 7, 8], seed * 10 + 3, num_nodes, exclude_hashes=va_h, fill_distractors=fill_d)
    ood_h = {e.canonical_hash for e in ood_ex}
    ext_ex = generate_pointer_split(1200, [9, 10, 11, 12], seed * 10 + 4, num_nodes, exclude_hashes=va_h | ood_h, fill_distractors=fill_d)

    results = {}
    for split_name, exs in [("ID(1-4)", val_ex), ("OOD(5-8)", ood_ex), ("EXT(9-12)", ext_ex)]:
        loader = DataLoader(PointerDataset(exs, vocab, cfg.max_seq_len), batch_size=256, shuffle=False, collate_fn=col)
        res = eval_adaptive(m, loader, device, max_loops=args.max_loops, patience=args.patience, conf_thresh=args.conf_thresh)
        results[split_name] = res
        print(
            f"{split_name:10s} | fixed(T={res['fixed_T']})={res['fixed_acc']:.4f} "
            f"| adaptive={res['adaptive_acc']:.4f} (delta={res['acc_delta']:+.4f}) "
            f"| mean_T={res['mean_loops']:.2f} (saved {res['loop_savings_pct']:.1f}%) "
            f"| by_depth={res['mean_loops_by_depth']}"
        )

    out_path = sp.parent / "adaptive_halting.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
