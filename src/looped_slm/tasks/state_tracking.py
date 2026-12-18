"""Task C: Global State Tracking (Sequential Variable Swaps & Copies).

Tests global state consistency under sequential multi-step mutations without
Chain-of-Thought tokens:
- Initial state assigns distinct values to K registers: r0=v3 r1=v7 r2=v1 ...
- A sequence of D operations mutates the global state:
    - `SWP ra rb`: swap values of registers ra and rb
    - `CPY ra rb`: copy value of ra into rb (rb := ra)
- Query `? rq`: predict the final value held in register rq after all D ops.
- Also provides exact per-step latent trajectory `state_t[rq]` for t=1..D
  (for Latent Trajectory Shaping) and guarantees 0-leakage via canonical hash.

- ID (train / val_id): D in [1, 4] operations
- OOD (test_ood):      D in [5, 8] operations
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Optional

from torch.utils.data import Dataset


class StateTrackingVocab:
    PAD = "<PAD>"
    BOS = "<BOS>"
    SEP = ";"
    SWP = "SWP"
    CPY = "CPY"
    NOP = "NOP"
    QUERY = "?"
    TASK_PTR = "<PTR>"
    TASK_STATE = "<STATE>"

    def __init__(self, num_regs: int = 6, num_vals: int = 16):
        self.num_regs = num_regs
        self.num_vals = num_vals
        specials = [self.PAD, self.BOS, self.SEP, self.SWP, self.CPY, self.NOP, self.QUERY, self.TASK_PTR, self.TASK_STATE]
        regs = [f"r{i}" for i in range(num_regs)]
        vals = [f"v{i:02d}" for i in range(num_vals)]
        self.itos = specials + regs + vals
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id = self.stoi[self.PAD]
        self.bos_id = self.stoi[self.BOS]

    @property
    def vocab_size(self) -> int:
        n = len(self.itos)
        return ((n + 15) // 16) * 16

    def reg_id(self, idx: int) -> int:
        return self.stoi[f"r{idx}"]

    def val_id(self, idx: int) -> int:
        return self.stoi[f"v{idx:02d}"]


@dataclass(frozen=True)
class StateExample:
    init_vals: tuple[int, ...]          # length num_regs
    ops: tuple[tuple[str, int, int], ...]  # (op_type, ra, rb)
    query_reg: int
    final_val: int
    step_vals: tuple[int, ...]          # value of query_reg after each step 1..D
    depth: int
    canonical_hash: str


def _canonical_hash(init_vals: tuple[int, ...], ops: tuple[tuple[str, int, int], ...], q: int) -> str:
    payload = f"{init_vals}|{ops}|{q}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def sample_state_example(
    rng: random.Random,
    depth: int,
    num_regs: int = 6,
    num_vals: int = 16,
    total_slots: Optional[int] = None,
) -> StateExample:
    # Distinct initial values across registers
    init = tuple(rng.sample(range(num_vals), num_regs))
    state = list(init)
    ops: list[tuple[str, int, int]] = []
    snapshots: list[list[int]] = []

    n_slots = max(depth, total_slots) if total_slots is not None else depth
    active_positions = set(rng.sample(range(n_slots), depth))

    for slot in range(n_slots):
        if slot in active_positions:
            op_type = rng.choice(["SWP", "CPY"])
            ra, rb = rng.sample(range(num_regs), 2)
            if op_type == "SWP":
                state[ra], state[rb] = state[rb], state[ra]
            else:
                state[rb] = state[ra]
            ops.append((op_type, ra, rb))
        else:
            ra, rb = rng.sample(range(num_regs), 2)
            ops.append(("NOP", ra, rb))
        snapshots.append(list(state))

    # Pick a query register touched by active ops when possible
    touched = {rb for op, _, rb in ops if op != "NOP"} | {ra for op, ra, _ in ops if op == "SWP"}
    q_reg = rng.choice(sorted(touched)) if touched else rng.randrange(num_regs)
    step_vals = tuple(snap[q_reg] for snap in snapshots)
    final_val = step_vals[-1]

    ops_t = tuple(ops)
    return StateExample(
        init_vals=init,
        ops=ops_t,
        query_reg=q_reg,
        final_val=final_val,
        step_vals=step_vals,
        depth=depth,
        canonical_hash=_canonical_hash(init, ops_t, q_reg),
    )


def generate_state_split(
    num_examples: int,
    depths: list[int],
    seed: int,
    num_regs: int = 6,
    num_vals: int = 16,
    exclude_hashes: Optional[set[str]] = None,
    total_slots: Optional[int] = None,
) -> list[StateExample]:
    rng = random.Random(seed)
    seen = set(exclude_hashes) if exclude_hashes else set()
    out: list[StateExample] = []

    per_d = num_examples // len(depths)
    rem = num_examples % len(depths)
    for i, d in enumerate(depths):
        target = per_d + (1 if i < rem else 0)
        count = 0
        while count < target:
            ex = sample_state_example(rng, depth=d, num_regs=num_regs, num_vals=num_vals, total_slots=total_slots)
            if ex.canonical_hash in seen:
                continue
            seen.add(ex.canonical_hash)
            out.append(ex)
            count += 1
    rng.shuffle(out)
    return out


class StateTrackingDataset(Dataset):
    """Encodes: <BOS> r0 v_0 r1 v_1 ... ; SWP r2 r4 ; CPY r1 r0 ; ... ? rq."""

    def __init__(self, examples: list[StateExample], vocab: StateTrackingVocab, max_seq_len: int = 96):
        self.vocab = vocab
        self.encoded: list[tuple[list[int], int, int, tuple[int, ...]]] = []
        sep_id = vocab.stoi[vocab.SEP]
        q_id = vocab.stoi[vocab.QUERY]
        for ex in examples:
            ids = [vocab.bos_id]
            for r_idx, v_idx in enumerate(ex.init_vals):
                ids.append(vocab.reg_id(r_idx))
                ids.append(vocab.val_id(v_idx))
            for op_type, ra, rb in ex.ops:
                ids.append(sep_id)
                ids.append(vocab.stoi[op_type])
                ids.append(vocab.reg_id(ra))
                ids.append(vocab.reg_id(rb))
            ids.extend([q_id, vocab.reg_id(ex.query_reg)])
            if len(ids) > max_seq_len:
                raise ValueError(f"Length {len(ids)} > max_seq_len {max_seq_len}")
            step_tok_ids = tuple(vocab.val_id(v) for v in ex.step_vals)
            self.encoded.append((ids, vocab.val_id(ex.final_val), ex.depth, step_tok_ids))

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> dict:
        ids, target, depth, step_tok_ids = self.encoded[idx]
        return {
            "input_ids": ids,
            "target_id": target,
            "depth": depth,
            "step_tok_ids": step_tok_ids,
            "length": len(ids),
        }
