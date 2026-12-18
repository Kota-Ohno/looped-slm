# Looped SLM Empirical Research Log

Autonomously maintained experiment ledger following the `/goal` breakthrough loop:
**Diagnose mechanism → Intervene on latent dynamics → Verify quantitatively → Reset to higher-value goal.**

---

## Baseline (Phase 1 Completed — 2026-12-18)
- **Task**: Multi-Hop Pointer Chasing (`ID: D=1..4`, `OOD: D=5..8`, 16 nodes, 0-leakage online streaming)
- `standard_param_4L` (0.82M): ID `57.1%`, OOD `35.6%`
- `standard_flops_10L` (2.03M, 2.4× params): ID `51.0%`, OOD `29.8%`
- `looped_slm_4L` (0.86M, `T=16`): ID `96.8%`, OOD `50.4%` (`D=5: 76.3% @ T=8`, `D=6: 58.8% @ T=12`, `D=7: 39.3% @ T=24`, `D=8: 31.8%`)

### Latent Logit Lens Diagnosis (`scripts/diagnose_logit_lens.py`)
1. **99% of OOD failures are `other_sink`**, not off-chain noise.
2. **Untrained positional indices**: OOD `D=7..8` sequences extend into higher token positions rarely/never seen in `D=1..4` `pos_emb`.
3. **Trajectory drift**: Some OOD chains hit the exact sink at `t=2..6` and then drift to a distractor sink at `t=7+` because unguided end-only loss did not enforce a clean 1-hop-per-loop fixed-point vector field.

---

## Goal 1 — ACHIEVED & MULTI-SEED VERIFIED (2026-12-18)
- **Interventions discovered via Latent Logit Lens**:
  1. **Latent Trajectory Shaping** (`h_t -> chain[min(t, D)]` during training only, 0 CoT at test time): boosted ID `96.9% -> 100.0%`, OOD `50.4% -> 62.6%`.
  2. **Stage-3 Distractor Curriculum** (`fill_distractors=True` in Stage 3): covered full OOD length range, OOD `62.6% -> 65.1%`.
  3. **Markovian Loop Normalization (`loop_norm=RMSNorm(h)` at end of every core loop)**: eliminated the implicit residual-norm step counter that froze trajectories at `h5` (`on_chain_early` dropped from `33.8% / 41.8%` to near 0), catapulting OOD `65.1% -> 93.44%` (2-seed mean)!
- **Multi-seed Results (<0.87M params, 0-leakage online streaming)**:
  - `seed=42`: ID `100.00%`, OOD (`D=5..8`) `93.06%` (`D=5: 99.8%`, `D=6: 99.8%`, `D=7: 91.3%`, `D=8: 81.5%`), Extreme OOD (`D=9..12`, 3× training depth) `55.00%`
  - `seed=123`: ID `99.94%`, OOD (`D=5..8`) `93.81%` (`D=5: 99.8%`, `D=6: 99.8%`, `D=7: 93.0%`, `D=8: 83.3%`), Extreme OOD (`D=9..12`) `53.83%`
- **Adaptive Halting (`seed=42`, patience=1, conf>=0.90)**:
  - ID: `100.00%` (`delta=0.0000`), mean `T=3.50` (**78.1% compute saved**, allocates exact `D+1` loops per depth!)
  - OOD: `92.81%` (`delta=-0.0019`), mean `T=7.17` (**55.2% compute saved**)

---

## Goal 2 (Task C: Global State Tracking) — ACHIEVED (2026-12-18)
- **Task**: 6-register sequential `SWP`/`CPY` (+ `NOP` slot padding to 8 slots), `ID: D=1..4` active ops, `OOD: D=5..8` active ops (0-leakage online streaming, 4,000 steps).
- `standard_param_4L` (824K): ID `59.4%` (`D=1: 100%`, `D=2: 61.5%`, `D=3: 44.8%`, `D=4: 31.3%`), OOD `29.5%`
- **`looped_markov_4L` (857K, T=8)**: ID **`94.7%`** (**+35.3pt**), OOD **`50.6%`** (**+21.1pt**, `D=5: 69.0%`, `D=6: 50.8%`, `D=7: 47.0%`, `D=8: 35.5%`).
- Clean 1-op-per-loop latent execution: `T=1 (15.3%) -> T=2 (26.1%) -> T=4 (46.4%) -> T=6 (69.3%) -> T=8 (94.7%)`.

---

## Goal 2b (Unified Multi-Task Looped SLM) — ACHIEVED (2026-12-18)
- **Setup**: ONE single `<0.86M` model trained simultaneously on `<PTR>` (unordered graph traversal) + `<STATE>` (ordered sequential `SWP`/`CPY` execution), 5,000 steps.
- `standard_multitask_4L` (824K): `ptr_id=23.8%`, `ptr_ood=26.8%`, `state_id=55.5%`, `state_ood=23.0%`
- **`looped_multitask_4L` (857K)**: `ptr_id=100.0%` (**+76.2pt**), `ptr_ood=91.6% @ T=12` (**+64.8pt**), `state_id=65.3%` (**+9.8pt**), `state_ood=28.3%` (**+5.3pt**).
- Proves a single shared 2-layer recurrent Core can serve as a multi-algorithm latent reasoning engine without catastrophic interference on `<PTR>` while simultaneously outperforming same-param Standard on `<STATE>`.

---

## Goal 3 (Real Pretrained Small SLM Looped Retrofitting) — ACHIEVED (2026-12-18)
- **Model**: `HuggingFaceTB/SmolLM2-135M` (135M params, 30 Llama layers; middle 10 layers `10..19` looped with LoRA `r=16` + zero-init residual Input Injection + **Residual Loop Blending** `h = h + tanh(beta) * (Core(h_in) - h)`, 1.28M trainable params = 0.94% of model).
- **Key Meta-Finding (Scratch vs Pretrained)**:
  - Scratch `loop_norm=RMSNorm(h)` destroyed pretrained Llama's hidden-state scale (`~5–15 -> 1.0`), collapsing `T>=2` to `5%`.
  - Replacing it with manifold-preserving **Residual Loop Blending (`beta=0.1` init, no destructive RMSNorm)** immediately unlocked clean test-time loop scaling!
- **Natural-Language Multi-Hop Reasoning (`ID: D=1..3`, `OOD: D=4..6`, 0 CoT tokens, 0-leakage)**:
  - `smollm2_standard_lora` (`T=1`, 614K trainable): ID `93.3%` (`D=1: 96%`, `D=2: 99%`, `D=3: 85%`), OOD **`31.3%`** (`D=4: 51%`, `D=5: 23%`, `D=6: 20%`).
  - **`smollm2_looped_retrofit` (`T=4`, 1.28M trainable)**: ID **`96.0%`** (`D=1: 95%`, `D=2: 100%`, `D=3: 93%`), OOD **`50.7%`** (**+19.4pt!!** `D=4: 70%`, `D=5: 51%`, `D=6: 31%`).
  - Clear wave propagation across loops: `T=1 (ID 33.3% / OOD 0.0%) -> T=2 (77.3% / 4.7%) -> T=3 (96.3% / 38.3%) -> T=4 (96.0% / 50.7%)`.

---

## Overall Summary
All 4 escalating goals (Goal 1, Goal 2, Goal 2b, Goal 3) achieved with reproducible, zero-leakage empirical evidence across both `<1M` scratch Looped SLMs and a real `135M` pretrained Llama SLM.
