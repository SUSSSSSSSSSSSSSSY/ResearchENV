# Conventions for coding agents (hqlab)

Research environment for comparing hybrid quantum-classical networks with matched classical twins.

- Python: always `.venv\Scripts\python` (Python 3.12, torch 2.11 CUDA build, PennyLane 0.45). Never `pip install`;
  every allowed dependency is already installed and pinned in `requirements-lock.txt`.
- Tests: `.venv\Scripts\python -m pytest tests -q`. Files under `tests/` are written by the maintainer and are
  read-only for agents; if a test looks wrong, report it, do not edit it.
- Package layout: `hqlab/<subpackage>/...`, one entry point `run.py`. Notebooks never train.
- Qubit/wire convention everywhere: wire 0 is the most significant bit of a basis-state index (PennyLane convention).
  State tensors in torchsim have shape `(B, 2, ..., 2)`; axis `q + 1` is wire `q`.
- Determinism: any randomness takes an explicit `torch.Generator` / `numpy.random.Generator` or a seed argument;
  never rely on global RNG state inside library code except where a function documents it.
- Data lives in `data/raw` (git-ignored, pre-downloaded). No network access at run time.
- Style: type hints on public functions, short docstrings stating shapes, no print statements in library code
  (use `logging`), ASCII-only source files except where a test requires otherwise.
- Do not create files outside the paths a spec lists; do not modify `configs/`, `hypotheses/` or `tests/`.
