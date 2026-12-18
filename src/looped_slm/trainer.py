"""Lightweight training and test-time loop-scaling evaluation utilities."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, asdict
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .model import LoopedTransformerLM


@dataclass
class TrainConfig:
    seed: int = 42
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.05
    max_steps: int = 1200
    warmup_steps: int = 100
    grad_clip: float = 1.0
    train_loops_min: int = 1
    train_loops_max: int = 1
    bptt_steps: Optional[int] = None
    eval_every: int = 200
    bf16: bool = True
    # Optional deep supervision: compute loss on last k steps or single sampled step
    deep_supervision: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_lr(step: int, max_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@torch.no_grad()
def evaluate_loop_sweep(
    model: LoopedTransformerLM,
    loader: DataLoader,
    device: torch.device,
    max_loops: int,
    eval_loops: list[int],
    bf16: bool = True,
) -> dict:
    """Evaluate accuracy across multiple test-time loop counts in a single sweep.

    Uses `return_all_steps=True` up to `max_loops` so every loop count `t in eval_loops`
    is scored consistently on the exact same forward trajectory.
    """
    model.eval()
    assert max(eval_loops) <= max_loops

    correct_by_t: dict[int, int] = {t: 0 for t in eval_loops}
    total_by_t: dict[int, int] = {t: 0 for t in eval_loops}
    depth_correct: dict[int, dict[int, int]] = {t: {} for t in eval_loops}
    depth_total: dict[int, dict[int, int]] = {t: {} for t in eval_loops}
    delta_sums = [0.0 for _ in range(max_loops)]
    n_batches = 0

    t0 = time.perf_counter()
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        answer_pos = batch["answer_pos"].to(device)
        target_ids = batch["target_ids"].to(device)
        depths = batch["depths"].tolist()

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
            out = model(
                input_ids,
                num_loops=max_loops,
                return_all_steps=True,
                return_diagnostics=True,
            )

        all_logits = out["all_logits"]
        step_deltas = out["step_deltas"]
        for i, d_val in enumerate(step_deltas):
            delta_sums[i] += d_val
        n_batches += 1

        batch_idx = torch.arange(input_ids.size(0), device=device)
        for t in eval_loops:
            logits_t = all_logits[t - 1][batch_idx, answer_pos]  # (B, V)
            preds = logits_t.argmax(dim=-1)
            matches = (preds == target_ids).tolist()
            correct_by_t[t] += sum(matches)
            total_by_t[t] += len(matches)
            for depth, ok in zip(depths, matches):
                depth_total[t][depth] = depth_total[t].get(depth, 0) + 1
                depth_correct[t][depth] = depth_correct[t].get(depth, 0) + int(ok)

    elapsed = time.perf_counter() - t0
    results_by_t = {}
    for t in eval_loops:
        overall = correct_by_t[t] / max(1, total_by_t[t])
        by_depth = {
            str(d): round(depth_correct[t][d] / max(1, depth_total[t][d]), 4)
            for d in sorted(depth_total[t].keys())
        }
        results_by_t[str(t)] = {
            "accuracy": round(overall, 4),
            "correct": correct_by_t[t],
            "total": total_by_t[t],
            "by_depth": by_depth,
        }

    mean_deltas = [round(s / max(1, n_batches), 5) for s in delta_sums]
    return {
        "eval_seconds": round(elapsed, 3),
        "by_loops": results_by_t,
        "mean_step_deltas": mean_deltas,
    }


def train_model(
    model: LoopedTransformerLM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
    val_eval_loops: list[int],
    log_prefix: str = "",
) -> dict:
    """Train a Standard or Looped model with AdamW + cosine schedule."""
    set_seed(cfg.seed)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))

    rng = random.Random(cfg.seed + 999)
    train_iter = iter(train_loader)
    history: list[dict] = []
    t_start = time.perf_counter()

    running_loss = 0.0
    running_acc = 0.0
    log_window = 0

    for step in range(1, cfg.max_steps + 1):
        model.train()
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        lr = _cosine_lr(step - 1, cfg.max_steps, cfg.warmup_steps, cfg.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        input_ids = batch["input_ids"].to(device)
        answer_pos = batch["answer_pos"].to(device)
        target_ids = batch["target_ids"].to(device)
        batch_idx = torch.arange(input_ids.size(0), device=device)

        num_loops = rng.randint(cfg.train_loops_min, cfg.train_loops_max)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.bf16 and device.type == "cuda"):
            out = model(
                input_ids,
                num_loops=num_loops,
                bptt_steps=cfg.bptt_steps,
                return_all_steps=cfg.deep_supervision,
            )
            if cfg.deep_supervision and num_loops > 1:
                # Average cross-entropy across all loop steps (encourages anytime convergence)
                losses = [
                    F.cross_entropy(step_logits[batch_idx, answer_pos], target_ids)
                    for step_logits in out["all_logits"]
                ]
                loss = sum(losses) / len(losses)
                logits_final = out["all_logits"][-1][batch_idx, answer_pos]
            else:
                logits_final = out["logits"][batch_idx, answer_pos]
                loss = F.cross_entropy(logits_final, target_ids)

        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        with torch.no_grad():
            acc = (logits_final.argmax(dim=-1) == target_ids).float().mean().item()
        running_loss += loss.item()
        running_acc += acc
        log_window += 1

        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            val_res = evaluate_loop_sweep(
                model,
                val_loader,
                device=device,
                max_loops=max(val_eval_loops),
                eval_loops=val_eval_loops,
                bf16=cfg.bf16,
            )
            rec = {
                "step": step,
                "train_loss": round(running_loss / max(1, log_window), 4),
                "train_acc": round(running_acc / max(1, log_window), 4),
                "lr": round(lr, 6),
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "val": val_res["by_loops"],
            }
            history.append(rec)
            val_summary = ", ".join(f"T={k}:{v['accuracy']:.3f}" for k, v in val_res["by_loops"].items())
            print(
                f"{log_prefix}[step {step:4d}/{cfg.max_steps}] "
                f"loss={rec['train_loss']:.4f} train_acc={rec['train_acc']:.3f} | val({val_summary}) "
                f"({rec['elapsed_s']:.1f}s)",
                flush=True,
            )
            running_loss = 0.0
            running_acc = 0.0
            log_window = 0

    return {
        "train_seconds": round(time.perf_counter() - t_start, 2),
        "history": history,
    }
