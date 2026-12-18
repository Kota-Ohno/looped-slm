"""Latent Logit Lens & Mechanistic Trajectory Diagnostics for Looped SLM.

Inspects step-by-step hidden state predictions, hop-tracking alignment,
representation norm drift, and failure mode decomposition on OOD depths.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from looped_slm.model import LoopedTransformerLM, ModelConfig
from looped_slm.tasks.implication import collate_implication_batch
from looped_slm.tasks.pointer_chasing import PointerDataset, PointerVocab, generate_pointer_split


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=str, default="runs/phase1_pointer_deeploop/seed_42/summary.json")
    p.add_argument("--model-key", type=str, default="looped_slm_4L")
    p.add_argument("--max-loops", type=int, default=16)
    p.add_argument("--n-samples", type=int, default=12)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary_path = Path(args.summary)
    d = json.loads(summary_path.read_text(encoding="utf-8"))
    cfg = ModelConfig(**d["models"][args.model_key]["model_config"])
    ckpt_path = summary_path.parent / f"{args.model_key}.pt"

    m = LoopedTransformerLM(cfg).to(device)
    m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    m.eval()

    seed = d["args"]["seed"]
    num_nodes = d["args"]["num_nodes"]
    vocab = PointerVocab(num_nodes)
    val_size = d["args"].get("val_size", 1600)
    ood_size = d["args"].get("ood_size", 1600)
    fill_d = d["args"].get("fill_distractors", False)
    val_ex = generate_pointer_split(val_size, [1, 2, 3, 4], seed * 10 + 2, num_nodes, fill_distractors=fill_d)
    ood_ex = generate_pointer_split(
        ood_size, [5, 6, 7, 8], seed * 10 + 3, num_nodes, exclude_hashes={e.canonical_hash for e in val_ex}, fill_distractors=fill_d
    )

    # 1. Sample trajectories on D=6, 7, 8
    d678 = [e for e in ood_ex if e.depth in (6, 7, 8)][: args.n_samples]
    ds = PointerDataset(d678, vocab, cfg.max_seq_len)
    batch = collate_implication_batch([ds[i] for i in range(len(ds))], pad_id=vocab.pad_id)
    x = batch["input_ids"].to(device)
    pos = batch["answer_pos"].to(device)

    with torch.no_grad():
        out = m(x, num_loops=args.max_loops, return_all_steps=True, return_diagnostics=True)

    print("=== Sample OOD Trajectories (Latent Logit Lens) ===")
    for i, ex in enumerate(d678[:8]):
        nxt = {u: v for u, v in ex.edges}
        chain = [ex.src]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        chain_toks = [f"v{n:02d}" for n in chain]
        preds = []
        for t in range(args.max_loops):
            tid = out["all_logits"][t][i, pos[i]].argmax().item()
            tok = vocab.itos[tid] if tid < len(vocab.itos) else f"#{tid}"
            hop = f"(h{chain_toks.index(tok)})" if tok in chain_toks else "(X)"
            preds.append(f"t{t+1}:{tok}{hop}")
        chain_str = "->".join(chain_toks)
        print(f"D={ex.depth} chain={chain_str}")
        print("  ", " ".join(preds[:8]))
        print("  ", " ".join(preds[8:]))

    # 2. Aggregate failure mode breakdown across ALL 400 D=7 and 400 D=8 examples
    print("\n=== Failure Mode Breakdown on ALL OOD D=5..8 (T=16) ===")
    all_ds = PointerDataset(ood_ex, vocab, cfg.max_seq_len)
    all_batch = collate_implication_batch([all_ds[i] for i in range(len(all_ds))], pad_id=vocab.pad_id)
    ax = all_batch["input_ids"].to(device)
    apos = all_batch["answer_pos"].to(device)
    with torch.no_grad():
        aout = m(ax, num_loops=args.max_loops, return_all_steps=True)
    final_preds = aout["all_logits"][-1][torch.arange(len(ood_ex), device=device), apos].argmax(dim=-1).tolist()

    for depth in (5, 6, 7, 8):
        idxs = [i for i, e in enumerate(ood_ex) if e.depth == depth]
        stats = {"exact_sink": 0, "on_chain_early": 0, "other_sink": 0, "non_sink_off_chain": 0}
        for i in idxs:
            ex = ood_ex[i]
            pred_tok = vocab.itos[final_preds[i]] if final_preds[i] < len(vocab.itos) else ""
            nxt = {u: v for u, v in ex.edges}
            chain = [ex.src]
            while chain[-1] in nxt:
                chain.append(nxt[chain[-1]])
            chain_toks = [f"v{n:02d}" for n in chain]
            all_lhs = {u for u, _ in ex.edges}
            all_rhs = {v for _, v in ex.edges}
            all_sinks = {f"v{v:02d}" for v in (all_rhs - all_lhs)}
            if pred_tok == chain_toks[-1]:
                stats["exact_sink"] += 1
            elif pred_tok in chain_toks:
                stats["on_chain_early"] += 1
            elif pred_tok in all_sinks:
                stats["other_sink"] += 1
            else:
                stats["non_sink_off_chain"] += 1
        n = len(idxs)
        pct = {k: f"{v/n:.1%}" for k, v in stats.items()}
        print(f"  D={depth} (n={n}): {pct}")


if __name__ == "__main__":
    main()
