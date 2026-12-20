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

## Overall Summary (Milestone 1)
All 4 escalating goals (Goal 1, Goal 2, Goal 2b, Goal 3) achieved with reproducible, zero-leakage empirical evidence across both `<1M` scratch Looped SLMs and a real `135M` pretrained Llama SLM.

---

## Milestone 2 — Zero-Forgetting Thinking Turbo Button + CoT Showdown (ACHIEVED — 2026-12-18)

### Architecture (`src/looped_slm/turbo.py` — `ZeroForgettingTurboLM`)
- **Turbo OFF (`T=1`)**: Completely disables LoRA adapters (`disable_adapter()`) and bypasses loop modules → **bitwise `0.000000` logit difference** and **`+0.0000` Perplexity delta** vs unmodified pretrained LLM (verified by unit tests & post-training checks on both Llama and Qwen2).
- **Turbo ON (`T>=2`)**: Activates Core Attention+FFN LoRA + per-channel Residual Input Injection + **Manifold-Scale-Preserving Residual Loop Blending** (`h_next = h_raw * (target_rms / rms(h_raw))`), solving Milestone 1's `T=6` accuracy dip and enabling monotonic OOD scaling all the way to `T=8`.

### Showdown 1: `HuggingFaceTB/SmolLM2-135M` (English, 30L, Core `10..19`)
Base General-Domain PPL: `14.7808` (0-leakage splits: `ID D=1..3`, `OOD D=4..6`)

| Model | General PPL (Delta) | ID (`D=1..3`) | **OOD (`D=4..6`)** | `D=4` | `D=5` | `D=6` | Latency (`ms/q`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `standard_lora` (`T=1`) | 15.06 (`+0.28`) | 94.0% | 32.0% | 43% | 35% | 18% | 34.3 ms |
| `cot_lora` (16.2 toks) | 14.72 (`-0.06`) | 100.0% | 99.3% | 100% | 99% | 99% | 666.4 ms |
| `zero_forgetting_turbo` (`T=1` OFF) | **14.78 (`+0.0000`, diff `0.0`)** | 12.7% | 7.0% | 9% | 6% | 6% | 34.0 ms |
| **`zero_forgetting_turbo` (`T=4` ON)** | **14.78 (`+0.0000`)** | 97.3% | 48.0% | 66% | 51% | 27% | **97.9 ms (6.8× vs CoT)** |
| **`zero_forgetting_turbo` (`T=6` ON)** | **14.78 (`+0.0000`)** | **99.0%** | 56.0% | 79% | 59% | 30% | **148.4 ms (4.5× vs CoT)** |
| **`zero_forgetting_turbo` (`T=8` ON)** | **14.78 (`+0.0000`)** | 97.7% | **57.7% (+25.7pt)** | **84%** | **59%** | **30%** | — |

### Showdown 2: `Qwen/Qwen2.5-0.5B-Instruct` (Japanese, 24L, Core `8..15`)
Base General-Japanese PPL: `15.4264` (0-leakage splits: `ID D=1..3`, `OOD D=4..6`)

| Model | General JA PPL (Delta) | ID (`D=1..3`) | **OOD (`D=4..6`)** | `D=4` | `D=5` | `D=6` | Latency (`ms/q`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `standard_lora` (`T=1`) | 53.84 (**`+38.41` severe forgetting!**) | 97.7% | 34.0% | 66% | 28% | 8% | 32.2 ms |
| `cot_lora` (16.8 toks) | 32.66 (**`+17.23` 2× worse!**) | 99.7% | 99.7% | 100% | 100% | 99% | 580.5 ms |
| `zero_forgetting_turbo` (`T=1` OFF) | **15.43 (`+0.0000`, diff `0.0`)** | 2.0% | 0.0% | 0% | 0% | 0% | 31.6 ms |
| **`zero_forgetting_turbo` (`T=4` ON)** | **15.43 (`+0.0000`)** | 97.3% | 25.3% | 51% | 21% | 4% | **89.1 ms (6.5× vs CoT)** |
| **`zero_forgetting_turbo` (`T=6` ON)** | **15.43 (`+0.0000`)** | **98.3%** | **56.0% (+22.0pt)** | **88%** | **56%** | **24%** | **129.1 ms (4.5× vs CoT)** |
| **`zero_forgetting_turbo` (`T=8` ON)** | **15.43 (`+0.0000`)** | 96.3% | **56.3% (+22.3pt)** | **86%** | **52%** | **31%** | — |

### Key Conclusions
1. **Zero-Forgetting is real & critical**: On Japanese `Qwen2.5-0.5B`, standard fine-tuning severely degraded general Japanese PPL (`+38.4` for Standard LoRA, `+17.2` for CoT LoRA), while `ZeroForgettingTurbo` preserved exact `0.000000` bitwise identity when OFF.
2. **Manifold-Scale-Preserving Loop Blending works across architectures**: Fixed the `T=6` dip on both Llama (135M) and Qwen2 (500M), achieving monotonic OOD scaling up to `T=8` (+22.3pt to +25.7pt over Standard LoRA).
3. **Clear Pareto Frontier vs CoT**: CoT wins on pure OOD accuracy (`99.3–99.7%`), while Turbo ON delivers **4.5×–6.8× lower latency** (1 token vs ~16.5 tokens) with **zero knowledge forgetting**.

---

## Milestone 3 — Auto-Turbo (Self-Routing Zero-Forgetting Thinking Turbo) on Japanese `Qwen2.5-0.5B-Instruct` (ACHIEVED — 2026-12-19)

### Architecture (`src/looped_slm/auto_turbo.py` — `AutoTurboLM`)
- **Pass-0 Entry Router (`TurboEntryRouter`, 58,369 params = 0.01% of model)**: Reads the frozen unmodified Pass-0 hidden state `h_0` (zero extra forward pass) and decides Turbo OFF (`T=1`, bitwise `0.000000` identical to base) vs Turbo ON.
- Trained with **Hard Negatives** (ordinary Japanese questions intentionally containing `規則`, `大阪`, `京都`, `出発`, `最終地点`, `つながる`, etc.) to prevent keyword cheating.

### Progression: v1 (`coda_conf`) → v2 (`h_t + rel_delta` Trap) → v3 (Step-Invariant `h_t`-only Gate)
1. **v1 (`coda_conf`, `runs/m3_auto_turbo_qwen05b_ja/seed_42/summary.json`)**: Ran the full 8-layer Coda on every loop step to check softmax stability.
   - General JA: `0/12` normal FP, `0/12` hard-neg FP, PPL `15.4264` (`+0.0000`).
   - ID `98.7%` (`T=4.01`, `131.8 ms`), OOD `41.3%` (`T=5.35`, `170.3 ms` vs Fixed `T=6` `52.0%`), Paraphrase `73.3%` (`135.1 ms`).
   - Mixed 50/50 latency: `96.1 ms/q` vs Fixed `T=6` `115.8 ms/q`.
2. **v2 (`h_t + h_t - h_{t-1} + rel_delta` trained on `T=2..7`, `runs/m3_auto_turbo_v2_qwen05b_ja/seed_42/summary.json`)**: Single Coda readout cut latency dramatically (`67.9 ms/q` mixed!), **BUT** fell into a **step-counter shortcut trap** on OOD:
   - Diagnostic (`task-537`): `p_halt` jumped to `0.99–1.00` at `T=5` for **every** depth `D=1..6`, and `rel_delta` collapsed from `~0.34` at `T=4` to `~0.22` at `T=5` regardless of depth (matching `T_train in [4, 6]`). Since 100% of `T>=5` training labels were `halt=1`, the gate learned `"if T>=5, always halt"`.
   - Result: OOD stalled at `T=4.94` (`43.3%`, range `42.7–44.0%` across `halt_thresh=0.50–0.92`).
3. **v3 (Step-Invariant `h_t`-only `TurboHaltingGate`, 58,369 params, trained ONLY on balanced steps `T=3, 4`, `runs/m3_auto_turbo_v3_qwen05b_ja/seed_42/summary.json`)**:
   - Removing `rel_delta` and training strictly on `T=3, 4` (where both `halt=0` and `halt=1` exist, `pos_rate=0.500`, 480 step vectors) destroyed the `T=5` shortcut while keeping Coda running **only once** at exit!

### Verified Side-by-Side Results (`runs/m3_auto_turbo_v3_qwen05b_ja/seed_42/summary.json`)
| Split (All Strictly Unseen) | N | Recall / FP | **v3 (`latent_gate`, Coda×1)** | v1 (`coda_conf`, Coda×T) | Fixed `T=6` |
| --- | ---: | ---: | --- | --- | --- |
| General JA (Normal) | 12 | **0/12 (0.0% FP)** | `T=1.00`, **38.4 ms** | — | — |
| General JA (**Hard Negatives**) | 12 | **0/12 (0.0% FP)** | `T=1.00`, **40.3 ms** | — | — |
| General JA Perplexity | 8 | **0/8 (0.0% FP)** | **PPL 15.4264 (`+0.0000`)** | — | — |
| Reasoning ID (`D=1..3`) | 150 | **100.0% recall** | **99.3%**, `T=4.50` (`D1:3.0, D2:4.2, D3:6.2`), **96.8 ms** | 98.7%, `T=4.01`, 121.1 ms | 99.3%, 106.1 ms |
| Reasoning OOD (`D=4..6`) | 150 | **100.0% recall** | **49.3%** (`50.7% @ th=0.70`), `T=7.03` (`D4:0.84, D5:0.32, D6:0.32`), **137.8 ms** | 41.3%, `T=5.35`, 166.3 ms | 52.0%, 107.4 ms |
| **Unseen Paraphrase** (`条件：…終点は`) | 30 | **100.0% recall** | **73.3%**, `T=3.47`, **77.4 ms** | 73.3%, `T=3.70`, 107.5 ms | 90.0%, 104.7 ms |

- **Diagnostic `halt_thresh` Sweep (Report Only)**:
  - `th=0.45`: ID `99.3%` (`T=4.49`) | OOD `48.7%` (`T=7.01`)
  - `th=0.50`: ID `99.3%` (`T=4.50`) | OOD `49.3%` (`T=7.03`)
  - `th=0.60`: ID `99.3%` (`T=4.61`) | OOD `49.3%` (`T=7.08`)
  - `th=0.70`: ID `99.3%` (`T=4.67`) | OOD `50.7%` (`T=7.16`)
- **Mixed 50/50 Workload Latency** (50% General JA + 50% ID/OOD Reasoning):
  - **v3 (`latent_gate`, Coda×1)**: **`78.3 ms/q`** (**1.36× faster than Fixed `T=6`**, **1.17× faster than v1**, **~7.4× faster than CoT's `580.5 ms/q`**)
  - v1 (`coda_conf`, Coda×T): `91.5 ms/q`
  - Fixed `T=6`: `106.8 ms/q`

---

## Milestone 4 — Zero-Forgetting Latent-Warp CoT (Stride-K Hybrid) on Japanese `Qwen2.5-0.5B-Instruct` (ACHIEVED — 2026-12-19)

### Concept & Implementation
- **Idea**: Combine explicit CoT's unbounded depth extrapolation with `ZeroForgettingTurboLM`'s latent multi-hop thinking: emit only **every `K`-th checkpoint node** explicitly while executing `K` hops silently inside recurrent Turbo passes (`num_loops = K + 1`: Pass 0 frozen base + `K` Turbo passes).
- **Code**: Added `ZeroForgettingTurboLM.generate_warp()` in `src/looped_slm/turbo.py` (with unit test `test_generate_warp_stops_at_eos_and_respects_max_tokens`, suite now **9/9 PASS**) and 5-way benchmark script `scripts/run_m4_hybrid_warp_ja.py`.
- **Anti-leakage & Tokenization Guarantees**:
  - Disjoint splits verified by `verify_disjoint_pointer_splits`: `val_id` (`120`, `D=1..4`), `ood_5_8` (`120`, `D=5..8`), `ext_9_12` (`120`, `D=9..12`). All hashes excluded from online streaming.
  - Entity names (`['大阪', '京都', '春', '夏', '秋', '冬', '山', '川', '海', '森', '星', '月', '花', '鳥', '風', '雪']`) are appended directly as exact single-token IDs (never string-joined and re-tokenized).
  - Core `layers[8..15]` Attention+FFN LoRA (`r=16, alpha=32`), `max_steps=800`, `batch_size=16`, `lr=3e-4`, 3-stage curriculum `D=[1..2] -> [1..3] -> [1..4]`.

### Verified 5-Way Comparison (`runs/m4_hybrid_warp_qwen05b_ja/seed_42/summary.json`)
Base General Japanese PPL: **`15.4264`**

| Model | Stride / Loops | General JA PPL (Δ) | `T=1` max diff | ID (`D=1..4`) | **OOD (`D=5..8`)** | **EXT (`D=9..12`)** | Mean Toks (OOD / EXT) | Latency `ms/q` (OOD / EXT) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_cot_lora` | `K=1 / T=1` | 23.3311 (`+7.9047`) | no-bypass | 97.5% | **97.5%** | **95.0%** | 19.1 / 27.6 | 516.6 / 785.7 |
| `standard_warp2` | `K=2 / T=1` | 38.1531 (`+22.7267`) | no-bypass | **99.2%** | 95.8% | 89.2% | 4.5 / 6.3 | **135.4 / 169.8** *(KV-cache)* |
| `standard_warp3` | `K=3 / T=1` | 43.6839 (`+28.2575`) | no-bypass | 98.3% | 91.7% | 81.7% | **3.6 / 5.0** | 158.4 / 203.2 *(KV-cache)* |
| **`turbo_warp2`** | **`K=2 / T=3`** | **`15.4264 (+0.0000)`** | **`0.000000`** | 96.7% | **95.8%** | **94.2%** | **4.4 / 6.4** | 275.1 / 493.2 *(no cache)* |
| `turbo_warp3` | `K=3 / T=4` | **`15.4264 (+0.0000)`** | **`0.000000`** | 97.5% | 80.0% | 80.0% | 3.9 / 5.8 | 384.1 / 453.5 *(no cache)* |

Per-depth accuracy highlights:
- `full_cot_lora`: `OOD {5:1.00, 6:1.00, 7:0.93, 8:0.97}` | `EXT {9:0.97, 10:0.90, 11:0.97, 12:0.97}`
- `standard_warp2`: `OOD {5:0.97, 6:0.97, 7:0.97, 8:0.93}` | `EXT {9:0.93, 10:0.97, 11:0.83, 12:0.83}`
- **`turbo_warp2`**: `OOD {5:0.97, 6:0.97, 7:0.93, 8:0.97}` | `EXT {9:0.90, 10:0.97, 11:1.00, 12:0.90}`
- `turbo_warp3`: `OOD {5:0.90, 6:0.80, 7:0.77, 8:0.73}` | `EXT {9:0.87, 10:0.80, 11:0.77, 12:0.77}`

### Honest 4-Axis Analysis & Key Takeaways
1. **Zero-Forgetting + Extreme Depth Extrapolation**: `turbo_warp2` preserves exact **`0.000000` bitwise identity** (`+0.0000` PPL) when Turbo is OFF, yet matches `full_cot_lora` within **0.8 pp** on **3× training depth** `EXT (D=9..12)` (**94.2% vs 95.0%**, beating `standard_warp2` by **+5.0 pp** whose PPL collapsed by **`+22.73`**).
2. **4.3× Token Compression**: `turbo_warp2` solves `D=9..12` in **`6.4` tokens** vs `27.6` tokens for `full_cot_lora` (and `4.4` vs `19.1` on `OOD`).
3. **Fair Latency Caveat**: `full_cot_lora`, `standard_warp2`, and `standard_warp3` used HuggingFace `model.generate` **with KV-cache**, whereas `turbo_warp2`/`turbo_warp3` used uncached `generate_warp()` (recomputing Prelude+Core+Coda every token). Even without KV-cache, `turbo_warp2` is **1.88× faster than `full_cot_lora` on OOD** (`275.1` vs `516.6 ms/q`) and **1.59× faster on EXT** (`493.2` vs `785.7 ms/q`). Adding KV-cache to `generate_warp` is the obvious next engineering lever.
4. **Why `turbo_warp3` lagged `turbo_warp2` (`80.0%` vs `94.2%`)**: Under the identical 800-step budget, `turbo_warp3` ended training at loss `0.0262` (`floss=0.0072`, `sloss=0.0451`) — **5× higher** than `turbo_warp2`'s `0.0051` (`floss=0.0006`, `sloss=0.0096`). Sample traces show `turbo_warp3` occasionally drifted one node off the stride-3 index or emitted `<EOS>` early; `K=2` (`T=3`) hit the sweet spot for convergence, extrapolation, and stability.

---

## Milestone 5 — KV-Cached Auto-Warp SLM (Full Integration of M2 + M3 + M4 + Fast Merged Core) (ACHIEVED — 2026-12-19)

### Engineering Diagnosis & Breakthrough
1. **Per-loop `DynamicCache` KV-Caching**: Added `use_cache=True` to `ZeroForgettingTurboLM.generate_warp()` and `AutoTurboLM.generate_auto_warp()` (`base_cache` covers non-overlapping Prelude/Core0/Coda; `loop_caches[t-1]` covers Core pass `t=1..T-1`). Verified `0.00000000` FP32 diff on both Llama and Qwen2 (**12/12 unit tests PASS**).
2. **Why naive PEFT `DynamicCache` was only `0.95–1.02×` faster than uncached**: Micro-profiling on `Qwen2.5-0.5B-Instruct` (AMD Radeon 8060S, `bsz=1`, prompt `len=112`) revealed the real bottleneck was **Python/PEFT dispatch, NOT FLOPs**:
   - Pure base 8L manual forward: **`5.28 ms`** (`24L = 16.22 ms`)
   - PEFT 8L adapters ON: **`12.12 ms`** (2.3× slower from 56 LoRA Linear wrappers!)
   - PEFT 8L adapters OFF: **`12.81 ms`** (2.4× slower even when bypassed!)
   - `_adapter_off()` walk alone: **`7.32 ms`** per call (`×2 = 14.6 ms/tok`!)
   - Result: `KV decode 1 tok (70.75 ms)` ≈ `KV prefill len=112 (71.17 ms)`!
3. **Solution (`enable_fast_inference()` in `src/looped_slm/turbo.py`)**: At inference time only, build two plain-PyTorch copies of ONLY the 8 Core layers (~260 MB total in 89 GiB VRAM, leaving underlying PEFT untouched): `_fast_base_core` (unmodified base weights, zero-forgetting!) and `_fast_turbo_core` (LoRA merged into plain `nn.Linear`).

### Verified Results (`runs/m5_auto_warp_kv_qwen05b_ja/seed_42/summary.json`)
- **Zero-Forgetting & Hard-Negative Entry Router (`58,369` params, trained with 20 normal + 20 ptr hard + 10 `経路` hard negatives)**:
  - Unseen General JA (30 prompts: 12 normal + 12 hard + 6 new `経路` hard): **`0/30` (0.0% FP)**!
  - General JA PPL (8 texts): **`15.4264 (+0.0000)`**, **`0/8` FP**.
  - Unseen Paraphrase Warp (`条件：…道のり：`, N=30): **`30/30 (100.0%)` router recall** *(honest note: Turbo Core accuracy on the unseen template was `16.7%`, showing the router generalized structurally while the Core adapter itself was trained only on `規則：…経路：`)*.
  - Exactness (PEFT KV vs uncached): `val_id 120/120 (100.0%)`, `ood_5_8 120/120 (100.0%)`, `ext_9_12 117/120 (97.5%)` (all 3 BF16 rounding diffs resolved in favor of KV: `95.8%` vs `94.2%`).
  - Note on `max_logit_diff=0.0625` in Eval 1/5: exact 1-ULP BF16 rounding difference between full SDPA prefill vs layer-by-layer cached forward (FP32 diff is `0.00000000`; PPL delta is `+0.0000`).

| Configuration | Gen JA (24) `ms/q` | ID (`D=1..4`) | **OOD (`D=5..8`)** | **EXT (`D=9..12`)** | Mixed 50/50 | **Speedup vs M4 `full_cot_lora`** |
| --- | ---: | --- | --- | --- | ---: | ---: |
| M4 `full_cot_lora` (KV, PPL `+7.90`) | — | 97.5% (`325.0 ms`) | 97.5% (`516.6 ms`) | 95.0% (`785.7 ms`) | — | `1.00×` |
| M5 `auto_warp2` (PEFT, uncached) | 64.3* | 96.7% (`157.3 ms`) | 95.8% (`276.3 ms`) | 94.2% (`433.5 ms`) | 202.4 ms* | `1.87× / 1.81×` |
| M5 `auto_warp2` (PEFT + KV-cache) | 36.0 | 96.7% (`160.5 ms`) | 95.8% (`284.4 ms`) | **95.8%** (`425.5 ms`) | 192.3 ms | `1.81× / 1.85×` |
| **M5 FAST Merged-Core `auto_warp2` (KV)** | **`21.5 ms`** | **96.7% (`83.1 ms`)** | **95.8% (`144.8 ms`)** | **95.8% (`247.1 ms`)** | **`103.7 ms`** | **`3.57× OOD / 3.18× EXT`!!** |

*(Mixed 50/50: 24 unseen General JA 1st-token + 12 OOD + 12 EXT. `always_nc` row uses always-on uncached `turbo_warp2` on General JA.)*

---

## Milestone 6 — Beyond Pointer Chasing: Japanese Stateful Arithmetic & Multi-Task Auto-Warp (ACHIEVED — 2026-12-19)

### 3-Act Scientific Arc: Discovering the Markovian & Computational-Density Laws
Tested on bounded (`0..9`) Japanese sequential arithmetic (`ID: D=2..5`, `OOD: D=6..9`, `EXT: D=10..13`, 0-leakage SHA-256 splits, `N=120` each, `Qwen/Qwen2.5-0.5B-Instruct`, `max_steps=800`, Fast Merged-Core KV-cache):

| Act / Model | Prompt / Stride | Gen JA PPL (Δ) | `T=1` diff | ID (`D=2..5`) | **OOD (`D=6..9`)** | **EXT (`D=10..13`)** | Toks (OOD/EXT) | Lat `ms/q` (OOD/EXT) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v1 (`次に…`)** `full_cot_lora` | non-Markovian | 16.36 (`+0.93`) | — | 100.0% | 15.0% | 7.5% | 16.0 / 16.1 | 426.8 / 423.9 |
| **v1 (`次に…`)** `standard_warp2` | non-Markovian, `K=2` | 16.94 (`+1.51`) | — | 97.5% | 14.2% | 13.3% | 4.0 / 3.5 | 113.1 / 95.1 |
| **v1 (`次に…`)** `turbo_warp2` | non-Markovian, `K=2, T=3` | **15.43 (`+0.0000`)** | **`0.000000`** | 99.2% | 10.8% | 13.3% | 3.6 / 3.8 | 144.8 / 132.9 |
| **v2 (Markov)** `full_cot_lora` | `(node, val)` graph | 18.18 (`+2.76`) | — | **100.0%** | **97.5%** | **86.7%** | 29.5 / 41.4 | 836.7 / 1212.6 |
| **v2 (Markov)** `standard_warp2` | `(node, val)`, `K=2, T=1` | 25.02 (`+9.59`) | — | 67.5% | 28.3% *(node 93.3%)* | 22.5% *(node 86.7%)* | 9.0 / 13.1 | 252.2 / 374.2 |
| **v2 (Markov)** `turbo_warp2` | `(node, val)`, `K=2, T=3` | **15.43 (`+0.0000`)** | **`0.000000`** | 62.5% | 22.5% *(node 73.3%)* | 9.2% *(node 60.0%)* | 8.9 / 12.0 | 433.3 / 507.0 |
| **v3 (Markov)** **`arith_turbo_warp1`** | **`(node, val)`, `K=1, T=2`** | **`15.43 (+0.0000)`** | **`0.000000`** | **98.3%** | **`88.3%`** (**+65.8pt**) | **`82.5%`** (**+73.3pt**) | **15.9 / 23.5** | **`271.4 / 412.6`** (**3.08× / 2.94×**) |

Per-depth `v3 arith_turbo_warp1`: `OOD {6:0.967, 7:0.933, 8:0.933, 9:0.700}` | `EXT {10:0.900, 11:0.800, 12:0.867, 13:0.733}`.

### Diagnostic Breakthroughs
1. **Act 1 → Act 2 (The Markovian Law)**: Value-only unindexed lists (`次に...`) forced ALL 3 models (including `full_cot_lora`, emitting exactly `16.0` tokens = `D=5` even on `D=13`) to learn an output-count EOS shortcut. Converting the task into a Markovian computation graph (`計算規則：uの次はvでdを足す/引く`) cured `full_cot_lora` immediately (`OOD 15.0% -> 97.5%`, `EXT 7.5% -> 86.7%`).
2. **Act 2 → Act 3 (The Computational-Density / Stride Law)**: Diagnostic node-vs-value scoring (`n=15` traces) proved `K=2` Warp models navigated the graph cleanly (`standard_warp2`: `final_NODE_acc = 100.0% ID / 93.3% OOD / 86.7% EXT` vs `final_VAL_acc = 80.0% / 46.7% / 33.3%`; `turbo_warp2`: `100.0% / 73.3% / 60.0%` vs `66.7% / 6.7% / 6.7%`), stalling specifically on fusing **6 composed ops** (2× {edge lookup, delta lookup, ±arithmetic}) into 1 jump (`final loss = 0.1229`). Switching to **`K=1, T=2` (`arith_turbo_warp1`)** dropped training loss **246×** (`0.1229 -> 0.0005`), lifted accuracy to **`98.3% ID / 88.3% OOD / 82.5% EXT`**, compressed tokens **1.8×** vs CoT, and ran **3.08× faster on OOD / 2.94× on EXT** with **`+0.0000` PPL**!

### Part B — Unified Multi-Task Zero-Forgetting Auto-Warp (`summary_v2_stateful_arith.json`)
ONE adapter (`turbo_warp2`, `1200` steps) + ONE `58,369`-param Pass-0 Entry Router serving **3 workloads simultaneously**:
- **General JA (40 unseen prompts)**: **`0/40` FP** (`normal 0/12`, `ptr_hard 0/12`, `route_hard 0/6`, `arith_hard 0/10`), PPL **`15.4264 (+0.0000, 0/8 FP)`**, `T=1` diff **`0.000000`**.
- **Pointer Chasing (`recall 100%`)**: ID **`99.17%`** (up from `96.67%`!), OOD **`98.33%`** (up from `95.83%`, beating single-task `full_cot_lora` `97.5%`!), EXT **`95.83%` @ `143.98 ms`**.
- **Stateful Arithmetic (`K=2, recall 100%`)**: ID `38.3%`, OOD `25.8%`, EXT `13.3%` *(limited by the same `K=2` 6-op fusion wall identified in Part A)*.

---

## Milestone 7 — Scaling Law (`0.5B` vs `1.5B`), `D=1..20` Extreme-Depth Cliff, & 3-Seed Rigor (ACHIEVED — 2026-12-19)

### Setup (`scripts/run_m7_scaling_and_limits.py`, `runs/m7_scaling_and_limits/summary.json`)
- **24 verified unique single-token JA entities**: `['大阪','京都','春','夏','秋','冬','山','川','海','森','星','月','花','鳥','風','雪','雲','雨','光','音','色','夢','空','火']`.
- **5 strictly disjoint 0-leakage splits** (`80` examples each = 20 per depth, `num_nodes=24`): `id_1_4` (`D=1..4`), `ood_5_8` (`D=5..8`), `ext1_9_12` (`D=9..12`), `ext2_13_16` (`D=13..16`), `ext3_17_20` (`D=17..20`, **5× training depth**!).
- All `turbo_warp` models evaluated with Fast Merged-Core KV-cache (`enable_fast_inference()`).

### Part A — `Qwen/Qwen2.5-0.5B-Instruct` 3-Seed Rigor (`seed=42, 123, 456`)
Base General JA PPL: **`15.4264`**

| Model | Gen JA PPL (Δ) | `ID` (`1..4`) | `OOD` (`5..8`) | `EXT1` (`9..12`) | `EXT2` (`13..16`) | **`EXT3` (`17..20`)** | Lat `EXT3` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_cot_lora` (`s=42`) | 23.24 (`+7.81`) | 100.0% | 98.8% | 98.8% | 100.0% | **95.0%** (`45.7t`) | 1125 ms |
| `standard_warp2` (3-seed mean±std) | 59.90±11.96 (`+44.47`) | 99.2±1.2% | 90.4±4.3% | 76.7±17.5% | 66.7±17.4% | 68.8±25.6% (`9.0t`) | 176 ms |
| **`turbo_warp2` (3-seed mean±std)** | **`15.43±0.00 (+0.0000)`** | **99.6±0.6%** | **90.8±4.1%** | **78.8±12.4%** | **66.7±19.3%** | **61.3±23.3%** (`9.1t`) | 438 ms |
| *(best seed `s=456` `turbo_warp2`)* | *`15.43 (+0.0000)`* | *`100.0%`* | *`96.3%`* | *`95.0%`* | *`92.5%`* | ***`93.8%`*** *(`10.1t`)* | *476 ms* |

- **Critical 3-Seed Insight**: A single lucky seed (`s=456`: `93.8%` on `D=17..20`, only 2 `early_eos` errors!) would have hidden high seed variance (`s=42`: `50.0%`, `s=123`: `40.0%`).
- **Geometric Compounding Fit & Root Cause of the Cliff**: Estimating `p_hop = 0.9729` from OOD predicts `EXT1=86.0%, EXT2=81.4%, EXT3=77.0%`, whereas observed 3-seed mean drops faster (`78.8%, 66.7%, 61.3%`). Error taxonomy proves **`early_eos`**, NOT off-chain hops, drives the steep tail drop (e.g., `0.5B turbo_warp2 s=123` `EXT3`: `early_eos=41, off_chain=7, max_tokens=0`; `std_warp2 s=123`: `early_eos=48, off_chain=3`).

### Part B — Scale-Up Verification on `Qwen/Qwen2.5-1.5B-Instruct` (`28L`, Core `9..19`, `seed=42`)
Base General JA PPL: **`8.0073`** (`grad_accum=2`, `micro_bs=8`, `max_steps=800`)

| Model | Gen JA PPL (Δ) | `T=1` diff | `ID` (`1..4`) | `OOD` (`5..8`) | `EXT1` (`9..12`) | `EXT2` (`13..16`) | **`EXT3` (`17..20`)** | Toks / Lat (`EXT3`) | Speedup vs CoT (`EXT3`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1.5B full_cot_lora` | 9.64 (`+1.63`) | — | 100.0% | 100.0% | 100.0% | 98.8% | **100.0%** | `42.8t` / `1579 ms` | `1.00×` |
| `1.5B standard_warp2` | 12.38 (`+4.37`) | — | 97.5% | **100.0%** | 97.5% | 96.3% | **100.0%** | `10.1t` / `269 ms` | **`5.87×`** |
| **`1.5B turbo_warp2` (`K=2, T=3`)** | **`8.01 (+0.0000)`** | **`0.000000`** | **100.0%** | **98.8%** | **96.3%** | **93.8%** | **`88.8%`** | `10.0t` / `512 ms` | **`3.08×`** |
| **`1.5B turbo_warp3` (`K=3, T=4`)** | **`8.01 (+0.0000)`** | **`0.000000`** | **100.0%** | **97.5%** | **96.3%** | **88.8%** | **`85.0%`** | **`8.5t` / `415 ms`** | **`3.81×`** (`OOD 4.70×`!) |

### Key Scaling Takeaways
1. **Model scale (`0.5B → 1.5B`) unlocks `K=3` (`turbo_warp3`)**: At `0.5B` (M4), `turbo_warp3` stalled at loss `0.0262` and `80.0%` on `D=9..12`. At `1.5B`, under the exact same 800 steps, final loss dropped **9.2×** (`0.0262 -> 0.00285`), `D=9..12` leaped **+16.3 pp (`80.0% -> 96.3%`)**, and **`D=17..20` (5× depth!) hit `85.0%` with `5.05×` fewer tokens (`8.46` vs `42.75`) and `3.81×` faster wall-clock latency (`415` vs `1579 ms`)**!
2. **Scale drastically suppresses `early_eos`**: On `EXT3 (D=17..20)`, `1.5B turbo_warp2` had only `6` `early_eos` errors and `3` `off_chain_hop` errors out of `80` queries (`88.8%`, **+27.5 pp** over `0.5B` 3-seed mean!), while maintaining exact **`0.000000` bitwise identity (`+0.0000` PPL)**.
3. **Knowledge destruction shrinks with scale but never hits zero without bypass**: General JA PPL delta of `standard_warp2` improved from `+44.47` (`0.5B`) to `+4.37` (`1.5B`), and `full_cot_lora` from `+7.81` to `+1.63` — still nonzero, proving the structural value of `ZeroForgettingTurboLM` even at `1.5B`.

---

## Milestone 8 — Paraphrase Generalization & Eliminating `early_eos` Instability (`0.5B`, 3 Seeds) (ACHIEVED — 2026-12-20)

### 3 Interventions (`scripts/run_m8_robust_warp_ja.py`, `src/looped_slm/tasks/ja_templates.py`)
Directly comparable to M5 (`para_m5`: `16.7%`) and M7 (`0.5B` 3-seed `EXT3`: `61.3 ± 23.3%`, exact same 24 JA entities and disjoint `D=1..20` splits, `N=80` each):
1. **Multi-Template Diversity**: 6 Japanese training templates (`std`, `rule_go`, `setting`, `guide`, `relation`, `list_head`), strictly disjoint from 3 unseen evaluation paraphrase templates (`para_m5`, `para_prose`, `para_arrow`).
2. **Rule-Density Coverage (0 depth leakage)**: Keep queried depth strictly `ID: D in [1..4]`; set `fill_distractors=True` on 50% of stage-2/3 batches (steps `251..1000`).
3. **Balanced `<EOS>` Calibration**: `eos_weight=0.35` on both `floss` and `sloss`, plus `CosineAnnealingLR(eta_min=3e-5)` over `1000` steps.

### Verified 3-Seed Results (`runs/m8_robust_warp_qwen05b_ja/summary.json`)
All 3 seeds (`42, 123, 456`) achieved **`post_train_t1_max_logit_diff = 0.000000`** and **`general_ppl = 15.4264 (+0.0000)`**.

#### A. Standard Template (`D=1..20`, 3-Seed Mean ± Std vs M7 Baseline)
| Bucket | M7 `turbo_warp2` | **M8 Robust `turbo_warp2`** | Gain | `early_eos` (M7 → M8) | `off_chain` (M7 → M8) | M8 Lat (`ms/q`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `id_1_4` (`D=1..4`) | 99.6 ± 0.6% | **100.0 ± 0.0%** | +0.4 pp | 0.0 → **0.0** | 0.3 → **0.0** | 100.4 ms |
| `ood_5_8` (`D=5..8`) | 90.8 ± 4.1% | **100.0 ± 0.0%** | **+9.2 pp** | 3.7 → **0.0** | 3.7 → **0.0** | 217.9 ms |
| `ext1_9_12` (`D=9..12`) | 78.8 ± 12.4% | **98.8 ± 1.0%** | **+20.0 pp** | 9.0 → **0.7** | 7.7 → **0.3** | 275.3 ms |
| `ext2_13_16` (`D=13..16`) | 66.7 ± 19.3% | **95.8 ± 3.3%** | **+29.1 pp** | 13.3 → **1.7** | 13.0 → **1.7** | 313.7 ms |
| **`ext3_17_20` (`D=17..20`)** | 61.3 ± 23.3% | **90.0 ± 2.7%** | **+28.7 pp** *(std 8.6× smaller!)* | 21.3 → **6.3** | 9.3 → **1.7** | 397.3 ms |

Per-seed `EXT3 (D=17..20)`: `s=42: 92.5% (e=3)`, `s=123: 86.3% (e=11)`, `s=456: 91.2% (e=5)`.

#### B. 3 Strictly Unseen Paraphrase Templates (3-Seed Mean ± Std)
| Unseen Template | M5 Baseline | **M8 ID (`D=1..4`)** | **M8 OOD (`D=5..8`)** | Part B Router Recall (`s=42`) |
| --- | ---: | ---: | ---: | ---: |
| `para_m5` (`条件：…道のり：`) | 16.7% | **99.6 ± 0.6%** | **98.3 ± 1.6%** | **100.0% / 100.0%** |
| `para_prose` (`手順：…順番：`) | — | **100.0 ± 0.0%** | **98.8 ± 1.0%** | **100.0% / 100.0%** |
| `para_arrow` (`対応：…⇒…結果の道：`) | — | **98.8 ± 0.0%** | **77.9 ± 4.6%** | **100.0% / 100.0%** |

#### C. Integrated `AutoTurboLM` Entry Router (`Part B`, `seed=42`)
- **Unseen General JA (36 prompts: 12 normal + 12 ptr hard + 6 route hard + 6 new template hard)**: **`0/36` (0.0% FP)**!
- **General JA PPL (8 texts)**: **`15.4264 (+0.0000)`**, **`0/8` FP**.
- **Unseen Paraphrase Recall**: **`100.0%`** on all 3 templates (ID and OOD).

---

## Milestone 9 — Adaptive Multi-Mode Auto-Warp (`OFF / K=1 / K=2` in ONE Model) (ACHIEVED — 2026-12-20)

### Architecture (`src/looped_slm/auto_turbo.py` — `TurboModeRouter`, `generate_adaptive_mode_warp()`)
- ONE `Qwen/Qwen2.5-0.5B-Instruct` + `ZeroForgettingTurboLM` + **ONE `58,499`-param Pass-0 `TurboModeRouter`** trained jointly (`1600` steps: odd = Pointer `K=2, T=3` with M8 multi-template + `fill_distractors=0.5` + `eos_w=0.35`; even = Stateful Arithmetic `K=1, T=2` with `eos_w=0.50`).
- Per-query routing strictly from frozen Pass-0 `h_0`:
  - **Mode 0**: General JA → `T=1` (unmodified base, bitwise `0.000000` diff, `+0.0000` PPL)
  - **Mode 1**: Stateful Arithmetic → `K=1, T=2` (1-hop step-by-step)
  - **Mode 2**: Pointer Chasing → `K=2, T=3` (2-hop compressed jump)

### Verified Results (`runs/m9_adaptive_mode_qwen05b_ja/seed_42/summary.json`)
- **3-Class Mode Routing Accuracy**: **`1,294 / 1,294` (`100.00%` — 0 routing errors!)** across ALL unseen sets:
  - General JA: **`46/46` → Mode 0** (`normal 12`, `ptr_hard 12`, `route_hard 6`, `template_hard 6`, `arith_hard 10`), `27.6 ms` avg.
  - General JA PPL (8 texts): **`15.4264 (+0.0000)`**, **`0/8` non-Mode-0**, `T=1` max diff **`0.000000`**.
  - Pointer `D=1..20`: **`400/400` → Mode 2**.
  - 3 Unseen Paraphrases (`id_1_4` + `ood_5_8`): **`480/480` → Mode 2**.
  - Stateful Arithmetic (`a_id` + `a_ood` + `a_ext`): **`360/360` → Mode 1**.

| Workload | Metric | M6/M8 Reference | **M9 Unified Model** | Routing | Latency (`ms/q`) |
| --- | --- | ---: | ---: | ---: | ---: |
| General JA (46) | FP / PPL Δ | 0/36, `+0.0000` | **`0/46`, `+0.0000`** | `46/46` M0 | `27.6 ms` |
| Arith `ID (D=2..5)` | Acc | 100.0% (CoT) / 98.3% (M6 v3) | **`100.0%`** (`8.0t`) | `100%` M1 | `257.4 ms` |
| Arith **`OOD (D=6..9)`** | Acc | 97.5% (CoT) / 25.8% (M6 MT) | **`99.2%`** (`16.0t`, **beats CoT!**) | `100%` M1 | `554.9 ms` *(1.51× vs CoT)* |
| Arith **`EXT (D=10..13)`** | Acc | 86.7% (CoT) / 13.3% (M6 MT) | **`89.2%`** (`24.1t`, **beats CoT!**) | `100%` M1 | `804.6 ms` *(1.51× vs CoT)* |
| Pointer `ID / OOD / EXT1` | Acc | 100.0 / 100.0 / 98.8% (M8) | **`100.0 / 98.8 / 96.3%`** | `100%` M2 | `112 / 197 / 283 ms` |
| Pointer `EXT2 / EXT3` | Acc | 95.8 / 90.0% (M8) | **`96.3 / 90.0%`** (`e=1, 7`) | `100%` M2 | `369 / 435 ms` |
| Unseen `para_m5` (ID/OOD) | Acc | 99.6 / 98.3% (M8) | **`96.3 / 96.3%`** | `100%` M2 | — |
| Unseen `para_prose` (ID/OOD) | Acc | 100.0 / 98.8% (M8) | **`100.0 / 98.8%`** | `100%` M2 | — |
| Unseen **`para_arrow` (`⇒`)** | Acc (ID/OOD) | 98.8 / 77.9% (M8) | **`98.8 / 93.8%`** (**+15.9 pp OOD!**) | `100%` M2 | — |

- **3-Workload Mixed Mean Latency (48 queries: 16 Gen + 16 Ptr + 16 Arith)**: **`305.6 ms/q`**.
- **Notable finding**: Joint multi-mode training (`K=1` for Arith + `K=2` for Pointer) eliminated M6 Part B's interference (`OOD Arith 25.8% -> 99.2%`, `EXT 13.3% -> 89.2%`, even beating single-task `full_cot_lora`'s `97.5% / 86.7%`!), while also boosting the unseen `⇒` arrow paraphrase template on OOD from `77.9%` to **`93.8%`**.

---

## Milestone 10 — Real Public Dataset Benchmark (`openai/gsm8k` + Zero-Shot `juletxara/mgsm` `ja`) (COMPLETED — 2026-12-20)

### Setup (`scripts/run_m10_gsm8k_mgsm.py`, `src/looped_slm/tasks/gsm8k_utils.py`)
- **Model**: `Qwen/Qwen2.5-0.5B-Instruct` (`24L`, `hidden_size=896`, Core `[8..16)`), `seed=42`, `460` optimizer steps (`eff_bsz=16`, ~1.0 epoch over `7,378` `openai/gsm8k` train examples containing `<<expr=val>>` annotations).
- **0-Leakage Check**: `verify_disjoint_questions` asserted `0` overlap between train and `gsm8k['test'][:250]`. Japanese `juletxara/mgsm` (`ja`, all `250` test items) is strictly **zero-shot cross-lingual** (zero Japanese math problems in training *or* router training!).
- **Compact Equation-Only CoT**: Extracting `<<expr=val>>` into `eq1; eq2\n#### ans` compresses GSM8K target length **`3.31×`** (`121.8 -> 36.8` tokens mean) and removes English prose.
- **Root-Cause Diagnosis (`beta`-Choking)**:
  - The initial `turbo_eq_short_t2` (`init_beta=0.15`, `lr=1e-4`, `adapter_lr=3e-4`) stalled at `loss=0.2533` (vs `eq_short_lora` `0.1822`) and trailed by `-8.8pp` EN / `-6.0pp` JA.
  - Inspecting the checkpoint revealed `turbo_adapter.beta` barely moved (`mean=0.1541`, **`tanh(beta)=0.1529`**, `tanh(|alpha|)=0.0102`), pinning **84.7%** of the hidden state entering Coda to the unmodified verbose base state `h_0`.
  - Unchoking residual blending (`init_beta=0.7` for `T=2`, `init_beta=0.5` for `T=3`) with a 3-group differential LR (`lora=2e-4`, `proj=1e-3`, `alpha/beta=3e-3`) raised `tanh(beta)` to `0.5819` (`T=2`) and `0.4264` (`T=3`), cutting training loss from `0.2533 -> 0.2086` and jumping accuracy by **`+9.2pp` EN / `+6.4pp` JA**.

### Verified 6-Arm Results (`runs/m10_gsm8k_mgsm_05b/results.json`)
| Arm | Trainable Params | Train Loss | `PPL_EN` (Δ) | `PPL_JA` (Δ) | `T=1` Diff | `GSM8K-EN` (250) | EN Tok / `bsz=1` ms | `MGSM-JA` (250) | JA Tok / `bsz=1` ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_zero_shot` | 0 | — | 11.1950 (+0.0000) | 15.4264 (+0.0000) | — | **42.8%** (107/250) | 288.7 / 8091 ms | 8.4% (21/250) | 212.4 / 6309 ms |
| `full_cot_lora` (All-24L) | 8.80M | 0.4894 | 11.0005 (-0.1945) | 15.2499 (-0.1765) | — | 36.0% (90/250) | 83.0 / 1959 ms | 8.0% (20/250) | 143.5 / 4145 ms |
| `eq_short_lora` (All-24L) | 8.80M | **0.1822** | 12.2204 (**+1.0254**) | 14.7012 (-0.7252) | — | 33.2% (83/250) | 39.4 / **992 ms** | 13.2% (33/250) | 34.0 / **950 ms** |
| `turbo_eq_short_t2` (v1, `β0=0.15`) | 7.47M | 0.2533 | **11.1950 (+0.0000)** | **15.4264 (+0.0000)** | `0.000000` | 24.4% (61/250) | 41.2 / 1373 ms | 7.2% (18/250) | 38.0 / 1511 ms |
| `turbo_eq_short_t2_beta07` (`β0=0.7`) | 7.47M | 0.2089 | **11.1950 (+0.0000)** | **15.4264 (+0.0000)** | `0.000000` | 31.6% (79/250) | 39.5 / 1274 ms | 12.8% (32/250) | 33.9 / 1027 ms |
| **`turbo_eq_short_t3_beta05`** (`T=3, β0=0.5`) | **7.47M** | 0.2086 | **11.1950 (+0.0000)** | **15.4264 (+0.0000)** | **`0.000000`** | **33.6%** (84/250) | 39.8 / 1455 ms | **13.6%** (34/250) | 34.2 / 1362 ms |

*(Latency is matched `bsz=1` wall-clock mean over the first 20 items of each test set after 3 warmups; `eq_short_lora` and `full_cot_lora` were `merge_and_unload()`'d before timing, and Turbo arms used `enable_fast_inference()` + exact per-loop `DynamicCache`.)*

### Error Breakdown (`correct / truncated / no_number / arithmetic_error / setup_or_logic_error`)
- `base_zero_shot`: EN `107 / 40 / 0 / 30 / 73` | JA `21 / 22 / 0 / 26 / 181`
- `full_cot_lora`: EN `90 / 1 / 0 / 44 / 115` | JA `20 / 42 / 0 / 42 / 146`
- `eq_short_lora`: EN `83 / 0 / 0 / 40 / 127` | JA `33 / 0 / 0 / 35 / 182`
- `turbo_eq_short_t2` (v1): EN `61 / 1 / 0 / 45 / 143` | JA `18 / 10 / 0 / 42 / 180`
- `turbo_eq_short_t2_beta07`: EN `79 / 0 / 0 / 46 / 125` | JA `32 / 0 / 0 / 40 / 178`
- **`turbo_eq_short_t3_beta05`**: EN `84 / 1 / 0 / 52 / 113` | JA `34 / 1 / 0 / 50 / 165`

Key diagnostic pattern: Increasing recurrent depth from `T=2` to `T=3` (`turbo_eq_short_t3_beta05`) cut **`setup_or_logic_error`** on both languages (`127 -> 113` EN, `182 -> 165` JA — even fewer than `full_cot_lora` `115` on EN!), while raw multi-digit **`arithmetic_error`** crept up (`40 -> 52` EN, `35 -> 50` JA). Recurrent depth helps formulate equations; exact arithmetic remains a bottleneck without external tools.

### Bilingual Pass-0 Router (`attached_arm=turbo_eq_short_t3_beta05`, `58,369` params)
Trained strictly on **`240` English GSM8K train questions** (zero Japanese math!) + `60` EN and `60` JA general/hard-negative prompts:
- General EN normal: **`0/30` (`0.0%` FP)** | hard neg: **`0/10` (`0.0%` FP)**
- General JA normal: **`0/30` (`0.0%` FP)** | hard neg: **`0/10` (`0.0%` FP)**
- `GSM8K-EN` test: **`250/250` (`100.0%` recall, `mean_p=1.000`)**
- Unseen **`MGSM-JA` test (zero-shot cross-lingual!)**: **`245/250` (`98.0%` recall, `mean_p=0.961`)**
- Raw non-chat-templated prose check: `ppl_ja_texts` **`0/8` (`0.0%` FP)**, `ppl_en_texts` `3/10` (`30.0%` FP — format shift between raw prose and chat-templated training prompts).
- `auto_off_probe_activated=False`, `auto_off_max_logit_diff=0.0625` (1-ULP BF16 difference on sequential `enable_fast_inference()` path; direct `T=1` check is exact `0.000000`).
- End-to-end `generate_auto_warp()` `bsz=1` latency (`n=20`): Gen EN Auto-OFF `1095.7 ms (0/20 ON, 30.5t)`, Gen JA Auto-OFF `823.5 ms (0/20 ON, 32.0t)`, GSM8K-EN Auto-ON `1642.9 ms (20/20 ON, 44.3t)`, MGSM-JA Auto-ON `1151.9 ms (17/20 ON, 38.3t)`.

### Exploratory Context (`Qwen/Qwen2.5-1.5B-Instruct`, `lr=2e-4`, aborted for runtime)
- Unmodified `1.5B` zero-shot: `PPL_EN=8.2208`, `PPL_JA=8.0073`, **`GSM8K-EN=72.0%`** (`237.4 tok`, `9274 ms`), `MGSM-JA=32.4%` (`196.0 tok`, `5345 ms`).
- Standard All-28L `full_cot_lora` (`lr=2e-4`, `920` steps) suffered severe catastrophic forgetting: **`PPL_EN=12.2994 (+4.0786)`**, **`PPL_JA=8.8957 (+0.8884)`**, **`GSM8K-EN=47.6% (-24.4pp)`**, `MGSM-JA=24.4% (-8.0pp)`.

### Honest Trade-Offs (Synthetic vs Real Public Datasets)
- **What worked**: With `beta` unchoked, `turbo_eq_short_t3_beta05` (`7.47M` Core-only params) **matched/beat `eq_short_lora` (`8.80M` All-24L) on both `GSM8K-EN` (`33.6%` vs `33.2%`) and zero-shot `MGSM-JA` (`13.6%` vs `13.2%`)**, beat `base_zero_shot` on `MGSM-JA` by **`+5.2pp` at `4.63×` speedup**, kept general knowledge forgetting at exact **`+0.0000` PPL** (`0.000000` diff when OFF, vs `+1.0254` for `eq_short_lora`), and achieved **`0/80` FP / `98.0%` zero-shot JA recall** with a `58K`-param English-math-only router.
- **Where the gap remains**: On `GSM8K-EN`, unmodified `base_zero_shot` (`42.8%` at `288.7 tok / 8091 ms`) still beats *all* compressed/GSM8K-SFT arms (`33.2–36.0%`), showing that stripping verbal reasoning down to ~40-token equations trades accuracy (`-9.2pp`) for speed (`5.56×` faster). Furthermore, because `T=3` runs Core 3 times per decoded token, `turbo_eq_short_t3_beta05` is **`1.47×` slower** than `eq_short_lora` (`1455 ms` vs `992 ms`) at equal output length.

---

## Milestone 11 — Causal Ablations, Live AST Calculator Decoding, Format-Robust Router & 3-Seed McNemar Test (COMPLETED — 2026-12-20)

### Motivation & Implementation
Addresses four reviewer-grade questions from Milestone 10:
1. **Live AST Calculator Decoding (`src/looped_slm/calc_decode.py`, `tests/test_calc_decode.py`)**: Whenever the model emits `=` before `####`, safely evaluate the expression via AST (`safe_eval_arithmetic`) and inject the exact result tokens into the KV-cache.
   - **Bug caught by unit test**: Multi-token chunk append (`1 < q_len < kv_len`) with `attention_mask=None` triggered SDPA top-left causal masking (`0.1553` logit mismatch). Fixed by feeding `[eq_token] + val_ids` 1 token at a time (`0.0` exact FP32 diff; **27/27 unit tests PASS**).
2. **Matched-LR (`lr=2e-4`) Causal Controls**: `eq_short_lora_lr2e4` (All-24L `r=16`, `8.80M`) and `core_eq_short_t1` (Core `[8..16)` `r=32`, `5.87M`, **`T=1` NO LOOP**).
3. **Format-Robust Bilingual Pass-0 Router**: Added `20` EN + `20` JA raw non-chat encyclopedia sentences (disjoint from `GENERAL_EN_TEXTS`/`GENERAL_JA_TEXTS`) as extra negatives to eliminate the `ppl_en_texts` `3/10` format-mismatch false positive.
4. **3-Seed Verification (`42, 123, 456`) + Exact Two-Sided Paired McNemar's Test** (`N=750` pooled EN and `750` JA items) comparing `core_eq_short_t1` vs `turbo_t3_beta05`.

### Phase 1 Results (`seed=42`, `runs/m11_rigor_and_calc/results.json`)
| Arm (`seed=42`, `lr=2e-4`) | Params | Loss | `PPL_EN` (Δ) | `PPL_JA` (Δ) | EN Raw / **+Calc** | EN Calc `arith_err` | JA Raw / **+Calc** | EN Calc `bsz=1` ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eq_short_lora_lr2e4` (All-24L) | 8.80M | 0.1669 | 12.8212 (**+1.6262**) | 15.2995 (-0.1269) | **36.8%** / **41.2%** | `40 → 1` | 14.4% / **17.2%** | 894 ms *(9.05× vs base)* |
| `core_eq_short_t1` (Core `T=1`) | 5.87M | 0.1766 | 10.6106 (-0.5844) | 15.4048 (-0.0216) | 30.4% / 36.4% | `31 → 1` | **14.8%** / 16.4% | 876 ms |
| `turbo_t2_beta07` (Core `T=2`) | 7.47M | 0.2089 | **11.1950 (+0.0000)** | **15.4264 (+0.0000)** | 31.6% / 34.0% | `46 → 3` | 12.8% / 13.6% | 1568 ms |
| `turbo_t3_beta05` (Core `T=3`) | 7.47M | 0.2086 | **11.1950 (+0.0000)** | **15.4264 (+0.0000)** | 33.6% / 36.0% | `52 → 0` | 13.6% / 14.4% | 1662 ms |

*(Note: `eq_short_lora_lr2e4 +calc` reached `41.2%` EN at `894 ms` vs `base_zero_shot` `42.8%` at `8091 ms`, and `17.2%` JA at `843 ms` vs `base_zero_shot` `8.4%` at `6309 ms` — at the cost of `PPL_EN +1.6262`.)*

### Phase 2 — 3-Seed Verification (`42, 123, 456`) & Pooled McNemar (`N=750`)
- All 3 `turbo_t3_beta05` seeds achieved **`T=1 max_logit_diff = 0.000000`**, **`PPL_EN = 11.1950 (+0.0000)`**, **`PPL_JA = 15.4264 (+0.0000)`**, and `tanh(β) ≈ 0.424–0.426`.
- Per-seed losses: `core_t1` `0.1766 / 0.1952 / 0.1790` vs `turbo_t3` `0.2086 / 0.2232 / 0.2096`.
- Per-seed `PPL_EN` for `core_t1`: `10.6106 (-0.5844) / 10.5679 (-0.6271) / 10.7034 (-0.4916)`.

| Metric | `core_eq_short_t1` (`T=1`, 3-seed) | `turbo_t3_beta05` (`T=3`, 3-seed) | Diff (Turbo − Core) | Pooled McNemar (`b, c`, `N=750`) | Exact Two-Sided `p` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `GSM8K-EN` Raw | 31.2 ± 0.7% *(30.4 / 31.6 / 31.6)* | 32.5 ± 1.8% *(33.6 / 30.4 / 33.6)* | +1.33 pp | `b=80, c=70` | `0.4626` (n.s.) |
| **`GSM8K-EN` +Calc** | **38.9 ± 2.6%** *(36.4 / 38.8 / 41.6)* | 35.5 ± 1.3% *(36.0 / 34.0 / 36.4)* | **-3.47 pp** | `b=47, c=73` | **`0.0221` (sig. Core T=1!)** |
| `MGSM-JA` Raw | 12.9 ± 1.8% *(14.8 / 11.2 / 12.8)* | 13.3 ± 0.5% *(13.6 / 13.6 / 12.8)* | +0.40 pp | `b=50, c=47` | `0.8392` (n.s.) |
| `MGSM-JA` +Calc | 14.3 ± 1.9% *(16.4 / 12.8 / 13.6)* | 14.0 ± 0.4% *(14.4 / 14.0 / 13.6)* | -0.27 pp | `b=52, c=54` | `0.9227` (n.s.) |

### Format-Robust Bilingual Pass-0 Router (`58,369` params, English GSM8K Train ONLY)
- `gen_en_normal`: **`0/30` (`0.0%` FP)** | `gen_en_hard_neg`: **`0/10` (`0.0%` FP)**
- `gen_ja_normal`: **`0/30` (`0.0%` FP)** | `gen_ja_hard_neg`: **`0/10` (`0.0%` FP)**
- `ppl_en_texts` (raw non-chat): **`0/10` (`0.0%` FP, fixed from `3/10`!)** | `ppl_ja_texts`: **`0/8` (`0.0%` FP)**
- **Total negatives FP: `0/98` (`0.0%`)**
- `gsm8k_en_test`: **`250/250` (`100.0%` recall)** | Unseen **`mgsm_ja_test_zeroshot`: `244/250` (`97.6%` recall, `mean_p=0.963`)**

### Key Scientific Takeaway (Honest Negative/Nuanced Result)
- Running 3 seeds + paired McNemar + live calculator overturned the naive single-seed (`s=42`) impression that `T=3` beats `T=1` on real GSM8K:
  1. In Raw decoding, `turbo_t3` vs `core_t1` is **statistically indistinguishable** (`p=0.463` EN, `p=0.839` JA).
  2. Once the live AST calculator eliminates arithmetic slips (`0–2` errors left per 250), **`core_t1` (`38.9%`) actually outperforms `turbo_t3` (`35.5%`) significantly on `GSM8K-EN` (`p=0.022`)**, because `turbo_t3`'s `β`-blended residual (`57.5%` frozen Pass-0 state) trained to a higher loss (`0.209–0.223` vs `0.177–0.195`) and left more equation-setup errors (`159.0` vs `151.3` avg).
  3. **What genuinely generalized from our synthetic work to real math datasets**: (a) equation-only compression + live AST calculator decoding (`41.2%` EN at `9.05×` speedup, `17.2%` JA at `2.05×` acc & `7.48×` speedup for All-24L; `38.9%` EN for Core-only), (b) exact mathematical zero-forgetting (`T=1 diff = 0.000000`, `PPL +0.0000`), and (c) the `58K`-param format-robust bilingual Pass-0 router (**`0/98` FP, `97.6%` zero-shot JA recall**).
  4. **Where recurrent depth genuinely wins**: structured multi-hop algorithmic tasks (Pointer Chasing `D=1..20`: `90.0%` at 5× depth; Markovian Arithmetic `D=6..13`: `99.2% / 89.2%`) — NOT `0.5B` open-domain GSM8K equation-setup with a frozen Pass-0 backbone.








