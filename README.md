# hqlab — hybrid vs classical neural networks

One codebase in which every hybrid quantum-classical model is trained, evaluated and compared against a
matched classical twin under identical conditions. Circuits run on `torchsim`, a batched PyTorch statevector
simulator (the default for training). PennyLane executes the same circuits as the reference that verifies
it, and as an alternative backend. Qiskit handles transpilation, noisy simulation and hardware.

- Design decisions and how the six guarantees are enforced: [docs/DESIGN.md](docs/DESIGN.md)
- Models, and which ones are still stubs: [docs/MODELS.md](docs/MODELS.md)
- Hypothesis cards: [hypotheses/](hypotheses/) (template: `hypotheses/TEMPLATE.md`)

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -c "import torchvision as tv; [tv.datasets.MNIST('data/raw', train=t, download=True) for t in (True, False)]; [tv.datasets.FashionMNIST('data/raw', train=t, download=True) for t in (True, False)]"
.venv\Scripts\python -m pytest tests -q
```

## Running experiments

Every number for the thesis goes through `run.py`, and notebooks only read `results/`.

```powershell
# one development run (seeds 100+ are for development)
.venv\Scripts\python run.py configs/experiments/E0_dressed.yaml --variant quantum --seed 100 --set data.subset=0.1

# every variant x every final seed listed in the config (needs a committed hypothesis card and a clean tree)
.venv\Scripts\python run.py configs/experiments/E0_dressed.yaml --all

# resolve and inspect a config without training
.venv\Scripts\python run.py configs/experiments/E0_dressed.yaml --variant twin --dry-run
```

Config precedence: `configs/base.yaml` < experiment file < `variants.<name>` < `--set key=value` < `--seed`.
Each run writes `runs/<experiment>/<run_id>/` with `config.yaml`, `env.json` (git hash, package versions),
`metrics.csv` (one row per epoch), `summary.json`, `test_preds.npz`, `shots.json` (quantum only) and
`checkpoints/`. It also appends one row to `results/results.parquet`.

## Comparing variants

```python
from hqlab.results import load_results, set_outcome
from hqlab.stats import compare_variants, compare_returns

df = load_results("results/results.parquet")
r = compare_variants(df, "E0", "quantum", "twin")   # per-seed McNemar + Holm, bootstrap CI over seeds
print(r["per_seed"], r["n_significant"], r["direction"])
set_outcome("results/results.parquet", "E0", "null")   # after applying the card's decision rule
```

## Starting a new experiment

1. Copy `hypotheses/TEMPLATE.md` to `hypotheses/E<k>.md` and fill it in.
2. Write `configs/experiments/E<k>_<name>.yaml` with `experiment`, `seeds` and `variants`.
3. Develop with seeds 100+ on `data.subset: 0.1`; tune the twin with the same budget as the quantum variant.
4. Commit the card and the code, then run `--all`. Record the outcome with `set_outcome`, whether it is
   positive, negative or null.

## Layout

```
configs/        base.yaml + one file per experiment
hypotheses/     one card per experiment, committed before final runs
hqlab/data      MNIST / Fashion-MNIST, fixed splits, subsets, downsampling, PCA, patches, 3-vectors
hqlab/sim       circuit IR, gates, batched statevector ops, measurement and shot sampling, noise
hqlab/backends  torchsim, pennylane, density (noisy), qiskit_backend (export, transpile, Aer, IBM)
hqlab/layers    QuantumLayer, encoders, ansatze, masked-MLP twins
hqlab/models    registry: dressed, vector_dressed, actor_critic, stubs for E2-E4
hqlab/train     staged trainer
hqlab/eval      metrics, calibration, shot sweeps
hqlab/stats     McNemar, Holm, bootstrap, Welch, Mann-Whitney, variant comparisons
hqlab/diagnostics  gradient variance, barren-plateau probe, Bloch lengths
hqlab/rl        CartPole A2C with a quantum critic
tests/          one file per milestone (M1-M10) + pipeline
```
