"""Task D: Japanese Multi-Step Sequential Arithmetic (Bounded 0..9).

Tests whether Zero-Forgetting Latent-Warp CoT generalizes beyond graph pointer chasing
to sequential numerical state transitions in Japanese:
- Initial state: single digit `init_val in [0, 9]`.
- `D` sequential operations `delta in {-4..-1, +1..+4}` constrained so every
  intermediate state stays strictly inside `[0, 9]` (single-token digits `[15..24]`
  in Qwen2.5 tokenizers!).
- Provides exact step-by-step `states` tuple `(init_val, s_1, ..., s_D)` for
  Latent Trajectory Shaping and Stride-K Warp checkpoints.
- Guarantees zero train/eval leakage via canonical SHA-256 hash deduplication.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ArithExample:
    init_val: int
    ops: tuple[int, ...]        # length D, each in {-4..-1, +1..+4}
    states: tuple[int, ...]     # length D+1: (init_val, s_1, ..., s_D)
    final_val: int
    depth: int
    canonical_hash: str


def _canonical_hash(init_val: int, ops: tuple[int, ...]) -> str:
    payload = f"{init_val}|{ops}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def sample_arith_example(
    rng: random.Random,
    depth: int,
    min_val: int = 0,
    max_val: int = 9,
    max_delta: int = 4,
) -> ArithExample:
    assert depth >= 1
    cur = rng.randint(min_val, max_val)
    init_val = cur
    ops: list[int] = []
    states: list[int] = [cur]

    for _ in range(depth):
        valid = [
            d for d in range(-max_delta, max_delta + 1)
            if d != 0 and min_val <= cur + d <= max_val
        ]
        assert valid, f"No valid delta from state {cur}"
        d = rng.choice(valid)
        cur += d
        ops.append(d)
        states.append(cur)

    ops_t = tuple(ops)
    states_t = tuple(states)
    return ArithExample(
        init_val=init_val,
        ops=ops_t,
        states=states_t,
        final_val=cur,
        depth=depth,
        canonical_hash=_canonical_hash(init_val, ops_t),
    )


def generate_arith_split(
    num_examples: int,
    depths: list[int],
    seed: int,
    exclude_hashes: Optional[set[str]] = None,
    min_val: int = 0,
    max_val: int = 9,
    max_delta: int = 4,
) -> list[ArithExample]:
    rng = random.Random(seed)
    seen = set(exclude_hashes) if exclude_hashes else set()
    out: list[ArithExample] = []

    per_d = num_examples // len(depths)
    rem = num_examples % len(depths)
    for i, d in enumerate(depths):
        target = per_d + (1 if i < rem else 0)
        count = 0
        guard = 0
        while count < target:
            guard += 1
            if guard > target * 100 + 2000:
                raise RuntimeError(f"Failed to sample unique arithmetic examples for depth={d}")
            ex = sample_arith_example(rng, depth=d, min_val=min_val, max_val=max_val, max_delta=max_delta)
            if ex.canonical_hash in seen:
                continue
            seen.add(ex.canonical_hash)
            out.append(ex)
            count += 1
    rng.shuffle(out)
    return out


def verify_disjoint_arith_splits(**splits: list[ArithExample]) -> dict[str, int]:
    hsets = {k: {e.canonical_hash for e in v} for k, v in splits.items()}
    names = list(hsets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = hsets[names[i]] & hsets[names[j]]
            if overlap:
                raise AssertionError(f"Leakage between {names[i]} and {names[j]}: {len(overlap)}")
    return {k: len(v) for k, v in hsets.items()}


def format_arith_ops_ja(ops: tuple[int, ...], anchored: bool = False) -> str:
    if anchored:
        return "。".join(f"手順{i + 1}で{abs(d)}を{'足す' if d > 0 else '引く'}" for i, d in enumerate(ops))
    return "。".join(f"次に{abs(d)}を{'足す' if d > 0 else '引く'}" for d in ops)


def format_arith_cot_pair(ex: ArithExample, anchored: bool = False) -> tuple[str, str]:
    ops_ja = format_arith_ops_ja(ex.ops, anchored=anchored)
    prompt = f"最初は{ex.init_val}。{ops_ja}。計算手順："
    trace = "→".join(str(v) for v in ex.states) + f"。答え：{ex.final_val}"
    return prompt, trace


def build_arith_warp_prompt_ids(
    ex: ArithExample,
    digit_tok_ids: list[int],
    tokenizer,
    anchored: bool = False,
) -> list[int]:
    """Encode prompt and append the exact single-token initial digit ID directly."""
    ops_ja = format_arith_ops_ja(ex.ops, anchored=anchored)
    prefix_ids = tokenizer.encode(f"最初は{ex.init_val}。{ops_ja}。経過：", add_special_tokens=True)
    return prefix_ids + [digit_tok_ids[ex.init_val]]


# ---------------------------------------------------------------------------
# v2: Markovian Stateful Arithmetic Computation Graph (node, value) pairs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StatefulArithExample:
    edges: tuple[tuple[int, int, int], ...]  # shuffled (u, v, delta) rules
    chain: tuple[int, ...]                   # backbone node indices, len = depth + 1
    src: int
    sink: int
    init_val: int
    ops: tuple[int, ...]                     # length depth, each in {-4..-1, +1..+4}
    states: tuple[int, ...]                  # length depth + 1, all in [0, 9]
    final_val: int
    depth: int
    canonical_hash: str


def _stateful_canonical_hash(edges: list[tuple[int, int, int]], src: int, init_val: int) -> str:
    payload = f"{sorted(edges)}|{src}|{init_val}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def sample_stateful_arith_example(
    rng: random.Random,
    depth: int,
    num_nodes: int = 16,
    min_val: int = 0,
    max_val: int = 9,
    max_delta: int = 4,
    num_distractor_chains: int = 2,
) -> StatefulArithExample:
    assert depth >= 1 and num_nodes >= depth + 3
    pool = list(range(num_nodes))
    rng.shuffle(pool)

    chain = pool[: depth + 1]
    src, sink = chain[0], chain[-1]

    cur = rng.randint(min_val, max_val)
    init_val = cur
    ops: list[int] = []
    states: list[int] = [cur]
    edges: list[tuple[int, int, int]] = []

    for i in range(depth):
        valid = [d for d in range(-max_delta, max_delta + 1) if d != 0 and min_val <= cur + d <= max_val]
        d = rng.choice(valid)
        cur += d
        ops.append(d)
        states.append(cur)
        edges.append((chain[i], chain[i + 1], d))

    # Add 1..num_distractor_chains distractor edges from remaining nodes (no cycles/collisions)
    rem = pool[depth + 1 :]
    idx = 0
    for _ in range(num_distractor_chains):
        if idx + 2 > len(rem):
            break
        u, v = rem[idx], rem[idx + 1]
        d = rng.choice([x for x in range(-max_delta, max_delta + 1) if x != 0])
        edges.append((u, v, d))
        idx += 2

    rng.shuffle(edges)
    return StatefulArithExample(
        edges=tuple(edges),
        chain=tuple(chain),
        src=src,
        sink=sink,
        init_val=init_val,
        ops=tuple(ops),
        states=tuple(states),
        final_val=cur,
        depth=depth,
        canonical_hash=_stateful_canonical_hash(edges, src, init_val),
    )


def generate_stateful_arith_split(
    num_examples: int,
    depths: list[int],
    seed: int,
    num_nodes: int = 16,
    exclude_hashes: Optional[set[str]] = None,
) -> list[StatefulArithExample]:
    rng = random.Random(seed)
    seen = set(exclude_hashes) if exclude_hashes else set()
    out: list[StatefulArithExample] = []

    per_d = num_examples // len(depths)
    rem = num_examples % len(depths)
    for i, d in enumerate(depths):
        target = per_d + (1 if i < rem else 0)
        count = 0
        guard = 0
        while count < target:
            guard += 1
            if guard > target * 100 + 2000:
                raise RuntimeError(f"Failed to sample unique stateful arithmetic examples for depth={d}")
            ex = sample_stateful_arith_example(rng, depth=d, num_nodes=num_nodes)
            if ex.canonical_hash in seen:
                continue
            seen.add(ex.canonical_hash)
            out.append(ex)
            count += 1
    rng.shuffle(out)
    return out


def verify_disjoint_stateful_arith_splits(**splits: list[StatefulArithExample]) -> dict[str, int]:
    hsets = {k: {e.canonical_hash for e in v} for k, v in splits.items()}
    names = list(hsets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = hsets[names[i]] & hsets[names[j]]
            if overlap:
                raise AssertionError(f"Leakage between {names[i]} and {names[j]}: {len(overlap)}")
    return {k: len(v) for k, v in hsets.items()}


def format_stateful_arith_rules(ex: StatefulArithExample, names: list[str]) -> str:
    return "。".join(
        f"{names[u]}の次は{names[v]}で{abs(d)}を{'足す' if d > 0 else '引く'}"
        for u, v, d in ex.edges
    )


def format_stateful_arith_cot_pair(ex: StatefulArithExample, names: list[str]) -> tuple[str, str]:
    rules = format_stateful_arith_rules(ex, names)
    prompt = f"計算規則：{rules}。開始：{names[ex.src]}{ex.init_val}。計算手順："
    trace = "→".join(f"{names[n]}{v}" for n, v in zip(ex.chain, ex.states)) + f"。答え：{ex.final_val}"
    return prompt, trace


def build_stateful_arith_warp_prompt_ids(
    ex: StatefulArithExample,
    names: list[str],
    name_tok_ids: list[int],
    digit_tok_ids: list[int],
    tokenizer,
) -> list[int]:
    """Encode rules prompt and directly append exact single-token [src_node, init_digit] IDs."""
    rules = format_stateful_arith_rules(ex, names)
    prefix_ids = tokenizer.encode(f"計算規則：{rules}。開始：", add_special_tokens=True)
    return prefix_ids + [name_tok_ids[ex.src], digit_tok_ids[ex.init_val]]
