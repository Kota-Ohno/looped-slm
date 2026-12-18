"""Task A2: Multi-Hop Pointer Chasing (Functional Graph Sink Prediction).

Given a shuffled list of directed edges `u -> v` forming multiple disjoint
directed chains (3 to 5 distinct sinks per graph, so guessing a sink is only
~20-25% accurate) and a query `? src =`, the model must follow the chain from
`src` to its terminal sink node in latent space (no CoT tokens).

- ID (train / val_id): chain hop depth D in [1, 4]
- OOD (test_ood):      chain hop depth D in [5, 8]
- Canonical hash deduplication guarantees zero leakage across splits.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Optional

import torch
from torch.utils.data import Dataset


class PointerVocab:
    PAD = "<PAD>"
    BOS = "<BOS>"
    ARROW = "->"
    SEP = ";"
    QUERY = "?"
    EQ = "="

    def __init__(self, num_nodes: int = 16):
        self.num_nodes = num_nodes
        specials = [self.PAD, self.BOS, self.ARROW, self.SEP, self.QUERY, self.EQ]
        nodes = [f"v{i:02d}" for i in range(num_nodes)]
        self.itos = specials + nodes
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id = self.stoi[self.PAD]
        self.bos_id = self.stoi[self.BOS]
        self.eq_id = self.stoi[self.EQ]

    @property
    def vocab_size(self) -> int:
        n = len(self.itos)
        return ((n + 15) // 16) * 16

    def node_id(self, idx: int) -> int:
        return self.stoi[f"v{idx:02d}"]


@dataclass(frozen=True)
class PointerExample:
    edges: tuple[tuple[int, int], ...]
    src: int
    sink: int
    depth: int
    num_sinks: int
    canonical_hash: str


def _canonical_hash(edges: list[tuple[int, int]], src: int) -> str:
    payload = f"{sorted(edges)}|{src}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _sample_pointer_example(
    rng: random.Random,
    depth: int,
    num_nodes: int = 16,
    num_distractor_chains: int = 3,
    fill_distractors: bool = False,
) -> Optional[PointerExample]:
    assert num_nodes >= depth + 3
    pool = list(range(num_nodes))
    rng.shuffle(pool)

    # Backbone chain: p[0] -> p[1] -> ... -> p[depth]
    backbone = pool[: depth + 1]
    src, sink = backbone[0], backbone[-1]
    edges: list[tuple[int, int]] = [(backbone[i], backbone[i + 1]) for i in range(depth)]

    # Build distractor chains from remaining nodes so there are multiple valid sinks
    rem = pool[depth + 1 :]
    sinks = 1
    idx = 0
    max_chains = 99 if fill_distractors else num_distractor_chains
    for _ in range(max_chains):
        if idx + 2 > len(rem):
            break
        # Distractor chain length 1..3
        max_len = min(3, len(rem) - idx - 1)
        if max_len < 1:
            break
        d_len = rng.randint(1, max_len)
        chain = rem[idx : idx + d_len + 1]
        for j in range(d_len):
            edges.append((chain[j], chain[j + 1]))
        idx += d_len + 1
        sinks += 1

    # Verify exact chain traversal from src
    nxt_map = {u: v for u, v in edges}
    cur = src
    steps = 0
    while cur in nxt_map:
        cur = nxt_map[cur]
        steps += 1
        if steps > num_nodes:
            return None
    if cur != sink or steps != depth:
        return None

    rng.shuffle(edges)
    return PointerExample(
        edges=tuple(edges),
        src=src,
        sink=sink,
        depth=depth,
        num_sinks=sinks,
        canonical_hash=_canonical_hash(edges, src),
    )


def generate_pointer_split(
    num_examples: int,
    depths: list[int],
    seed: int,
    num_nodes: int = 16,
    exclude_hashes: Optional[set[str]] = None,
    fill_distractors: bool = False,
) -> list[PointerExample]:
    rng = random.Random(seed)
    seen = set(exclude_hashes) if exclude_hashes else set()
    out: list[PointerExample] = []

    per_d = num_examples // len(depths)
    rem = num_examples % len(depths)
    for i, d in enumerate(depths):
        target = per_d + (1 if i < rem else 0)
        count = 0
        guard = 0
        while count < target:
            guard += 1
            if guard > target * 50 + 1000:
                raise RuntimeError(f"Failed to sample unique pointer examples for depth={d}")
            ex = _sample_pointer_example(rng, depth=d, num_nodes=num_nodes, fill_distractors=fill_distractors)
            if ex is None or ex.canonical_hash in seen:
                continue
            seen.add(ex.canonical_hash)
            out.append(ex)
            count += 1
    rng.shuffle(out)
    return out


def verify_disjoint_pointer_splits(**splits: list[PointerExample]) -> dict[str, int]:
    hsets = {k: {e.canonical_hash for e in v} for k, v in splits.items()}
    names = list(hsets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = hsets[names[i]] & hsets[names[j]]
            if overlap:
                raise AssertionError(f"Leakage between {names[i]} and {names[j]}: {len(overlap)}")
    return {k: len(v) for k, v in hsets.items()}


class PointerDataset(Dataset):
    """Compact token encoding: <BOS> u1 v1 ; u2 v2 ; ... ? src = -> predict sink."""

    def __init__(self, examples: list[PointerExample], vocab: PointerVocab, max_seq_len: int = 96):
        self.vocab = vocab
        self.encoded: list[tuple[list[int], int, int]] = []
        sep_id = vocab.stoi[vocab.SEP]
        q_id = vocab.stoi[vocab.QUERY]
        eq_id = vocab.eq_id
        for ex in examples:
            ids = [vocab.bos_id]
            for i, (u, v) in enumerate(ex.edges):
                if i > 0:
                    ids.append(sep_id)
                ids.append(vocab.node_id(u))
                ids.append(vocab.node_id(v))
            ids.extend([q_id, vocab.node_id(ex.src)])
            if len(ids) > max_seq_len:
                raise ValueError(f"Length {len(ids)} > max_seq_len {max_seq_len}")
            self.encoded.append((ids, vocab.node_id(ex.sink), ex.depth))

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> dict:
        ids, target, depth = self.encoded[idx]
        return {"input_ids": ids, "target_id": target, "depth": depth, "length": len(ids)}
