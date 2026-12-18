"""Task A: Multi-Hop Directed Implication Graph Reachability.

Designed to test iterative latent reasoning (depth generalization) without
Chain-of-Thought tokens and without trivial statistical shortcuts:
- Edges are shuffled randomly in the prompt.
- Negative examples are hard negatives (broken bridge or reversed path) with
  identical graph size, node pool, and edge count distribution to positives.
- Exact shortest-path hop depth D is controlled per example:
    - ID (train / val_id): D in [1, 4]
    - OOD (test_ood):      D in [5, 8]
- Canonical hash deduplication guarantees zero leakage across splits.
"""

from __future__ import annotations

import hashlib
import random
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
from torch.utils.data import Dataset


class ImplicationVocab:
    """Compact exact vocabulary for directed implication graphs."""

    PAD = "<PAD>"
    BOS = "<BOS>"
    EOS = "<EOS>"
    ARROW = "->"
    SEP = ";"
    QUERY = "?"
    EQ = "="
    YES = "YES"
    NO = "NO"

    def __init__(self, num_nodes: int = 32):
        self.num_nodes = num_nodes
        specials = [self.PAD, self.BOS, self.EOS, self.ARROW, self.SEP, self.QUERY, self.EQ, self.YES, self.NO]
        nodes = [f"v{i:02d}" for i in range(num_nodes)]
        self.itos: list[str] = specials + nodes
        self.stoi: dict[str, int] = {tok: idx for idx, tok in enumerate(self.itos)}
        self.pad_id = self.stoi[self.PAD]
        self.bos_id = self.stoi[self.BOS]
        self.eos_id = self.stoi[self.EOS]
        self.eq_id = self.stoi[self.EQ]
        self.yes_id = self.stoi[self.YES]
        self.no_id = self.stoi[self.NO]

    @property
    def vocab_size(self) -> int:
        # Round up to multiple of 16 for clean GPU matmul alignment
        n = len(self.itos)
        return ((n + 15) // 16) * 16

    def node_token(self, idx: int) -> str:
        return f"v{idx:02d}"

    def encode_tokens(self, tokens: list[str]) -> list[int]:
        return [self.stoi[t] for t in tokens]


@dataclass(frozen=True)
class ImplicationExample:
    edges: tuple[tuple[int, int], ...]
    src: int
    tgt: int
    label: bool  # True -> YES, False -> NO
    depth: int   # Shortest path length for positive, or matched difficulty depth for hard negative
    neg_type: str  # "pos", "broken_chain", "reverse_path"
    canonical_hash: str


def _shortest_path_len(edges: Iterable[tuple[int, int]], src: int, tgt: int) -> Optional[int]:
    adj: dict[int, list[int]] = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
    q = deque([(src, 0)])
    visited = {src}
    while q:
        node, dist = q.popleft()
        if node == tgt:
            return dist
        for nxt in adj.get(node, ()):
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, dist + 1))
    return None


def _canonical_hash(edges: Iterable[tuple[int, int]], src: int, tgt: int) -> str:
    # Canonicalize edge set (order-independent) + query pair
    sorted_edges = sorted(set(edges))
    payload = f"{sorted_edges}|{src}->{tgt}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _sample_single_example(
    rng: random.Random,
    depth: int,
    label: bool,
    num_nodes: int,
    num_distractor_edges: int,
) -> Optional[ImplicationExample]:
    """Generate one graph reachability example of controlled hop depth."""
    assert depth >= 1
    assert num_nodes >= depth + 4

    pool = list(range(num_nodes))
    rng.shuffle(pool)

    edges: set[tuple[int, int]] = set()
    neg_type = "pos"

    if label:
        # Build backbone path of exact length `depth`: p[0] -> p[1] -> ... -> p[depth]
        path = pool[: depth + 1]
        src, tgt = path[0], path[-1]
        for i in range(depth):
            edges.add((path[i], path[i + 1]))
        used_nodes = set(path)
        unused_nodes = pool[depth + 1 :]
    else:
        neg_type = rng.choice(["broken_chain", "reverse_path"])
        if neg_type == "reverse_path":
            # Path exists from tgt -> src of length `depth`, NOT src -> tgt
            path = pool[: depth + 1]
            tgt, src = path[0], path[-1]
            for i in range(depth):
                edges.add((path[i], path[i + 1]))
            used_nodes = set(path)
            unused_nodes = pool[depth + 1 :]
        else:
            # Broken chain: src -> ... -> break_a, and break_b -> ... -> tgt
            # Total chain edges = depth (by adding 1 extra node), matching edge count of positive
            path = pool[: depth + 2]
            split = rng.randint(1, depth)  # gap between path[split-1] and path[split+1]
            src, tgt = path[0], path[-1]
            for i in range(depth + 1):
                if i == split - 1:
                    continue  # missing bridge edge!
                edges.add((path[i], path[i + 1]))
            used_nodes = set(path)
            unused_nodes = pool[depth + 2 :]

    # Add distractor edges without altering shortest path (for pos) or creating reachability (for neg)
    active_nodes = list(used_nodes) + unused_nodes[: max(4, num_distractor_edges)]
    attempts = 0
    added = 0
    while added < num_distractor_edges and attempts < num_distractor_edges * 12:
        attempts += 1
        u = rng.choice(active_nodes)
        v = rng.choice(active_nodes)
        if u == v or (u, v) in edges:
            continue
        edges.add((u, v))
        dist = _shortest_path_len(edges, src, tgt)
        if label:
            # Must preserve exact shortest path length == depth (no shortcut created!)
            if dist != depth:
                edges.remove((u, v))
                continue
        else:
            # Must remain unreachable
            if dist is not None:
                edges.remove((u, v))
                continue
        added += 1

    # Final strict verification
    final_dist = _shortest_path_len(edges, src, tgt)
    if label and final_dist != depth:
        return None
    if (not label) and final_dist is not None:
        return None

    edge_list = list(edges)
    rng.shuffle(edge_list)
    chash = _canonical_hash(edge_list, src, tgt)
    return ImplicationExample(
        edges=tuple(edge_list),
        src=src,
        tgt=tgt,
        label=label,
        depth=depth,
        neg_type=neg_type,
        canonical_hash=chash,
    )


def generate_implication_split(
    num_examples: int,
    depths: list[int],
    seed: int,
    num_nodes: int = 24,
    distractor_range: tuple[int, int] = (4, 10),
    exclude_hashes: Optional[set[str]] = None,
) -> list[ImplicationExample]:
    """Generate a balanced, deduplicated split of multi-hop implication examples."""
    rng = random.Random(seed)
    seen: set[str] = set(exclude_hashes) if exclude_hashes else set()
    examples: list[ImplicationExample] = []

    # Balanced across (depth, label) pairs
    combos = [(d, lbl) for d in depths for lbl in (True, False)]
    per_combo = num_examples // len(combos)
    remainder = num_examples % len(combos)

    for idx, (d, lbl) in enumerate(combos):
        target = per_combo + (1 if idx < remainder else 0)
        count = 0
        guard = 0
        while count < target:
            guard += 1
            if guard > target * 50 + 1000:
                raise RuntimeError(f"Failed to sample enough unique examples for depth={d}, label={lbl}")
            n_dist = rng.randint(distractor_range[0], distractor_range[1])
            ex = _sample_single_example(rng, depth=d, label=lbl, num_nodes=num_nodes, num_distractor_edges=n_dist)
            if ex is None or ex.canonical_hash in seen:
                continue
            seen.add(ex.canonical_hash)
            examples.append(ex)
            count += 1

    rng.shuffle(examples)
    return examples


def verify_disjoint_splits(**splits: list[ImplicationExample]) -> dict[str, int]:
    """Assert zero canonical-hash overlap between any pair of splits."""
    hash_sets = {name: {ex.canonical_hash for ex in items} for name, items in splits.items()}
    names = list(hash_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = hash_sets[names[i]] & hash_sets[names[j]]
            if overlap:
                raise AssertionError(
                    f"Data leakage detected between '{names[i]}' and '{names[j]}': {len(overlap)} overlapping hashes"
                )
    return {name: len(hset) for name, hset in hash_sets.items()}


class ImplicationDataset(Dataset):
    """PyTorch Dataset encoding implication graphs into causal LM sequences.

    Sequence format:
        <BOS> u1 -> v1 ; u2 -> v2 ; ... ? src tgt = <ANS>
    We predict <ANS> (YES or NO) at the position of `=` (index `answer_pos - 1`),
    so `input_ids` stops at `=` and `target_id` is `YES` or `NO`.
    """

    def __init__(self, examples: list[ImplicationExample], vocab: ImplicationVocab, max_seq_len: int = 128):
        self.examples = examples
        self.vocab = vocab
        self.max_seq_len = max_seq_len
        self.encoded: list[tuple[list[int], int, int, bool]] = []

        for ex in examples:
            tokens = [vocab.BOS]
            for i, (u, v) in enumerate(ex.edges):
                if i > 0:
                    tokens.append(vocab.SEP)
                tokens.append(vocab.node_token(u))
                tokens.append(vocab.ARROW)
                tokens.append(vocab.node_token(v))
            tokens.extend([vocab.QUERY, vocab.node_token(ex.src), vocab.node_token(ex.tgt), vocab.EQ])
            ids = vocab.encode_tokens(tokens)
            if len(ids) > max_seq_len:
                raise ValueError(f"Encoded sequence length {len(ids)} exceeds max_seq_len {max_seq_len}")
            target = vocab.yes_id if ex.label else vocab.no_id
            self.encoded.append((ids, target, ex.depth, ex.label))

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> dict:
        ids, target, depth, label = self.encoded[idx]
        return {
            "input_ids": ids,
            "target_id": target,
            "depth": depth,
            "label": label,
            "length": len(ids),
        }


def collate_implication_batch(batch: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(item["length"] for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    answer_pos = torch.zeros(bsz, dtype=torch.long)
    target_ids = torch.zeros(bsz, dtype=torch.long)
    depths = torch.zeros(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        seq = item["input_ids"]
        n = len(seq)
        input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
        answer_pos[i] = n - 1  # position of '=' token, which predicts YES/NO
        target_ids[i] = item["target_id"]
        depths[i] = item["depth"]

    return {
        "input_ids": input_ids,
        "answer_pos": answer_pos,
        "target_ids": target_ids,
        "depths": depths,
    }
