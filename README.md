# Looped SLM Lab

Empirical study on applying **Looped Transformers (Recurrent Depth / Latent Thinking)** to ultra-small language models (SLMs) for multi-step reasoning, state tracking, and global consistency without external deterministic solvers.

## Environment
Uses the verified local ROCm PyTorch environment:
- `C:\AI\slm-windows\.venv\Scripts\python.exe` (Python 3.13.15, PyTorch 2.13.0+rocm10.0.0, AMD Radeon 8060S)

## Quickstart
```powershell
$PY = "C:\AI\slm-windows\.venv\Scripts\python.exe"
$env:PYTHONPATH = "src"

# Run unit tests
& $PY -m unittest discover -s tests -v

# Run Phase 1 Pointer Chasing comparison (online streaming + curriculum)
& $PY scripts/run_phase1_pointer_curriculum.py --seed 42 --max-steps 5000
```
