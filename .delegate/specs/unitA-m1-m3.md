# Spec: Unit A - skeleton, data module, torchsim + PennyLane backends (milestones M1-M3)

## Goal and context
Build the foundation of `hqlab`, a research environment where every hybrid quantum-classical model is
trained and compared against a matched classical twin under identical conditions (a PhD researcher's
thesis code; readers are the researcher and future collaborators). This unit delivers: config resolution
and run folders (M1), deterministic MNIST/Fashion-MNIST data splits and transforms (M2), and the circuit
IR with two execution backends: the fast in-house batched PyTorch statevector simulator `torchsim`
(default for training) and a `pennylane` backend used as the reference that verifies torchsim (M3).
Later units add QuantumLayer/twins, trainer, eval, stats, RL, noise and Qiskit on top of these interfaces,
so names and signatures below are binding.

## Triage
- Leverage estimate: ~1300 code lines / ~260 spec lines = 5
- Delegated part: all implementation files listed under Files.
- Kept by Claude: configs, hypothesis cards, docs, tests, review.

## Decisions
- PennyLane role -> torchsim is the training default; PennyLane is the reference/alternative backend executing the same IR (source: user)
- Scope of whole build -> M1-M10, done in 3 units; this is unit A (source: user)
- Environment -> project `.venv`, CUDA torch build; default `device: cpu` (source: user + default)
- Data source -> torchvision MNIST/FashionMNIST already downloaded into `data/raw`, `download=False` by default (source: user)
- `dense64` in the original spec means a learned classical compressor; it lives in the model config, not data (source: user). Data `features` default is `flat784`.
- Subset applies to train, val AND test, stratified per class (source: default)
- Run id format `{experiment}-{variant}-s{seed}-{YYYYmmddTHHMMSS}`; collision -> suffix `-1`, `-2`, ... (source: default)
- Shot sampling: joint sampling from full-register probabilities per measurement basis; PennyLane backend computes exact state/probabilities with PennyLane and samples with the same hqlab sampler, so both backends give identical shot outputs for the same generator (source: default)
- Shot outputs carry no gradient (evaluation only) (source: default)

## Files
- Create: `hqlab/__init__.py` (`__version__ = "0.1.0"`)
- Create: `hqlab/config.py`
- Create: `hqlab/runlog.py`
- Create: `hqlab/data/__init__.py` (exports `load_data`, `DataSplits`, `Split`)
- Create: `hqlab/data/datasets.py`
- Create: `hqlab/data/transforms.py`
- Create: `hqlab/sim/__init__.py`, `hqlab/sim/circuit.py`, `hqlab/sim/gates.py`, `hqlab/sim/state.py`, `hqlab/sim/measure.py`
- Create: `hqlab/backends/__init__.py` (exports `get_backend`, `Backend`), `hqlab/backends/base.py`, `hqlab/backends/torchsim.py`, `hqlab/backends/pennylane_backend.py`
- Create: `run.py` (M1 version: `--dry-run` path fully working; without `--dry-run` it must exit with code 3 and print `training pipeline not implemented yet (unit B)` to stderr)
- Create: `runs/.gitkeep`, `results/.gitkeep`, `notebooks/.gitkeep`, and empty package dirs with `__init__.py` for later units: `hqlab/layers`, `hqlab/models`, `hqlab/rl`, `hqlab/train`, `hqlab/eval`, `hqlab/stats`, `hqlab/diagnostics`

## Read-only
- `tests/conftest.py`
- `tests/test_m1_skeleton.py`
- `tests/test_m2_data.py`
- `tests/test_m3_torchsim.py`
- `configs/base.yaml`
- `configs/experiments/E0_dressed.yaml`
- `hypotheses/E0.md`
- `hypotheses/TEMPLATE.md`
- `AGENTS.md`

## Out of scope
- QuantumLayer, encoders/ansatze as modules, twins, models, trainer, eval, stats, diagnostics, RL, noise, Qiskit (later units).
- No new dependencies, no network, no changes to configs, hypotheses or tests.
- No CLI flags beyond those listed for run.py.

## Verified environment facts
- Python 3.12.10 in `.venv`; torch 2.11.0+cu128 (CUDA available), torchvision 0.26.0, pennylane 0.45.1, pennylane_lightning 0.45.0, numpy 2.5.4, scipy 1.18.1, pandas 3.1.1, PyYAML 6.0.4, scikit-learn 1.9.1 (verified: pip list)
- `torchvision.datasets.MNIST("data/raw", train=..., download=False)` and `FashionMNIST` load offline; `.data` uint8 (N,28,28), `.targets` int64; train 60000, test 10000 (verified: loaded both)
- PennyLane wire 0 is the MSB of the state index: `PauliX(0)` on 2 wires gives state index 2 (verified: qml.state probe)
- `qml.Rot(phi, theta, omega)` matrix == `RZ(omega) @ RY(theta) @ RZ(phi)` (verified: qml.matrix comparison)
- PennyLane `default.qubit` with `interface="torch"`, `diff_method="backprop"` supports parameter broadcasting with mixed batched (B,) and scalar parameters, and batched `qml.QubitUnitary` of shape (B,2,2); a list of `qml.expval` returns a list of (B,) tensors; `qml.probs(wires=...)` returns (B, 2^k); gradients flow to both torch inputs (verified: probe)
- If no gate parameter is batched, PennyLane returns unbatched outputs (shape (n,) / (2^n,)); the backend must expand them to B rows (verified by reasoning on broadcasting rules; handle it)
- `yaml.safe_load("1e-3")` returns the STRING "1e-3" (YAML 1.1 needs a dot); `parse_override` must fall back to `float()` for such strings (verified: PyYAML behaviour)
- `torch.binomial(count, prob, generator=g)` exists and is deterministic for a fixed CPU generator (verified: torch API)
- The repo has no commits yet; `git rev-parse` fails until the maintainer commits, so `git_info` must handle failures by returning `None` hash (verified: fresh `git init`)

## Interfaces

### hqlab/config.py
| Name | Signature | Behaviour |
|---|---|---|
| `deep_merge` | `(a: dict, b: dict) -> dict` | New dict; dicts merged recursively, any other value (lists included) replaced by `b`'s. Inputs never mutated (deepcopy). |
| `parse_override` | `(s: str) -> tuple[list[str], Any]` | Split at the first `=`; key split on `.`; value via `yaml.safe_load`; if result is `str` and `float(result)` succeeds, return the float. No `=` -> `ValueError`. |
| `set_by_path` | `(cfg: dict, path: list[str], value) -> None` | In place; a path element that is all digits indexes into a list; missing dict keys are created. |
| `load_config` | `(path, overrides: Sequence[str] = (), variant: str \| None = None, seed: int \| None = None, base_path=None) -> dict` | `base_path` default = `<repo>/configs/base.yaml` where `<repo> = Path(hqlab.__file__).parents[1]`. Order: `deep_merge(base, file)`; if `variant` given: look up `cfg["variants"][variant]` (missing -> `KeyError`), apply each dotted key with `set_by_path` (parsing nothing: values are already YAML values), and set `cfg["variant"] = variant`; then each `--set` override; then `cfg["seed"] = seed` if given. The `variants` and `seeds` keys stay in the resolved dict. Returns plain dict. |
| `save_config` | `(cfg: dict, path) -> None` | `yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)`, utf-8. |

### hqlab/runlog.py
| Name | Signature | Behaviour |
|---|---|---|
| `repo_root` | `() -> Path` | `Path(hqlab.__file__).resolve().parents[1]` |
| `git_info` | `(path=None) -> dict` | `{"git_hash": short hash from git rev-parse --short HEAD or None, "git_dirty": bool or None}`; dirty = `git status --porcelain --untracked-files=no` non-empty. Any failure (not a repo, no commits, git missing) -> `None` values, never raises. |
| `package_versions` | `() -> dict[str,str]` | `importlib.metadata.version` for torch, torchvision, pennylane, pennylane_lightning, numpy, scipy, statsmodels, pandas, pyarrow, PyYAML, scikit-learn, gymnasium, qiskit, qiskit-aer; keys are those names lower-cased with `-` kept (`pyyaml` for PyYAML); missing package -> `None` |
| `make_run_id` | `(cfg, now: datetime \| None = None) -> str` | `f"{experiment or 'adhoc'}-{variant}-s{seed}-{now:%Y%m%dT%H%M%S}"` |
| `create_run_dir` | `(cfg, now=None) -> Path` | `Path(cfg["logging"]["runs_dir"]) / (experiment or "adhoc") / run_id`; if it exists append `-1`, `-2`, ...; `mkdir(parents=True)`; writes `config.yaml` (save_config) and `env.json` with keys `git_hash`, `git_dirty`, `python` (sys.version), `platform` (platform.platform()), `packages` (package_versions()), `cuda_available` (bool), `command` (" ".join(sys.argv)), `created` (ISO time). Relative `runs_dir` is relative to the current working directory. |

### run.py (M1 version)
`python run.py CONFIG [--variant NAME] [--seed INT] [--set KEY=VALUE ...] [--dry-run] [--all]`
(`--set` may repeat; `argparse` with `action="append"`). `--dry-run`: resolve config, create run dir, print the
resolved YAML, and as the LAST stdout line print `run_dir: <absolute or relative path>`; exit 0.
`--all` and normal mode: exit 3 with the message above (unit B implements them).

### hqlab/data
`load_data(data_cfg: dict) -> DataSplits`

`Split`: dataclass with `x: Tensor`, `y: Tensor (int64)`, `idx: Tensor (int64, indices into the OFFICIAL split it came from; train and val index the official train set, test the official test set)`, `__len__`.
`DataSplits`: dataclass with `train`, `val`, `test` (Split), `n_classes: int`, `feature_shape: tuple`, `meta: dict`.

Algorithm (exact, so that splits never change):
1. Load official train/test with torchvision (`mnist` -> MNIST, `fashion_mnist` -> FashionMNIST) from `data_cfg["root"]`, `download=data_cfg.get("download", False)`. Images -> float32 /255, shape (N,28,28).
2. If `classes` is a list: keep only those labels in both official sets, relabel to position in the list.
3. Validation split from the (filtered) official train set: `rng = np.random.default_rng(split_seed)`; for each class `c` in ascending order: `ids = np.flatnonzero(y == c)`; `perm = rng.permutation(ids)`; `n_val = round(val_fraction * len(ids))`; val gets `perm[:n_val]`, train the rest.
4. Subset (if `subset < 1.0`): `rng2 = np.random.default_rng(split_seed + 1)`; for split in order train, val, test and each class ascending: `perm = rng2.permutation(class_ids_of_split)`; keep `perm[:max(1, round(subset * len))]`.
5. Sort each split's indices ascending; build x/y from them. `idx` stores original official indices (before relabel/filter, i.e. positions in the torchvision tensors).
6. Features (`data_cfg["features"]`):
   - `flat784`: (N,784).
   - `image`: (N,1,28,28).
   - `down{K}x{K}`: `downsample(images, K)` -> (N,K*K).
   - `pca{K}`: sklearn `PCA(n_components=K, svd_solver="full")` fit on the train split's flat784 features only; transform all splits; then min-max scale each component with the TRAIN min and max (train becomes exactly [0,1]; val/test are not clamped). Store fitted objects in `meta["pca"]`.
   - `patches{K}s{S}`: `m = ceil((28-K)/S) + 1` patches per axis; total pad `P = (m-1)*S + K - 28`; `pad = P // 2` before (and `P - P//2` after) on both axes (for K=3,S=3: 30x30, 100 patches). x shape (N, m*m, K*K); `meta["patch_positions"]` = (m*m, 2) int64 grid indices (row, col).
   - unknown -> `ValueError`.
7. `feature_shape = tuple(train.x.shape[1:])`; `n_classes = len(classes) or 10`.

`hqlab/data/transforms.py`:
| Name | Signature | Behaviour |
|---|---|---|
| `downsample` | `(images (N,H,W), k) -> (N,k*k)` | `F.adaptive_avg_pool2d` to (k,k), flattened row-major |
| `extract_patches` | `(images (N,H,W), k, stride, pad=0) -> (patches (N,P,k*k), positions (P,2) int64)` | zero-pad `pad` on all four sides; grid `m = (H + 2*pad - k)//stride + 1` per axis (square/rect via H and W separately); patches row-major over the grid, each flattened row-major; positions are grid (row, col) |
| `group_vectors` | `(x (N,D), k=3) -> (N, ceil(D/k), k)` | zero-pad the last dim to a multiple of k, then reshape |

### hqlab/sim/circuit.py - circuit IR (shared by every backend)
```python
@dataclass(frozen=True)
class P:            # gate-parameter reference
    src: str        # "data" | "weight" | "const"
    index: int = -1
    value: float = 0.0
def D(i: int) -> P: ...   # data[:, i]
def W(i: int) -> P: ...   # weights[i]
def C(v: float) -> P: ... # constant
@dataclass(frozen=True)
class Op:
    name: str
    wires: tuple[int, ...]
    params: tuple[P, ...] = ()
GATES: dict[str, int] = {"RX": 1, "RY": 1, "RZ": 1, "Rot": 3, "AxisAngle": 3, "H": 0, "X": 0, "Y": 0, "Z": 0, "CNOT": 0, "CZ": 0}
class Circuit:
    def __init__(self, n_qubits: int, ops: list[Op], readout: str = "z", n_data: int | None = None, n_weights: int | None = None): ...
    # n_data / n_weights default to (max referenced index + 1) or 0; validates gate names, param counts,
    # wire counts (2 for CNOT/CZ, 1 otherwise), wire range, readout in {"z","bloch","probs"}; ValueError otherwise.
    out_dim: int  # z -> n, bloch -> 3n, probs -> 2**n
```
`AxisAngle` params are the vector (vx, vy, vz). `Rot` params are (phi, theta, omega) as in PennyLane.

### hqlab/sim/gates.py
Every angle function accepts a real tensor of any batch shape `(...)` and returns `(..., 2, 2)` complex with
dtype complex64 for float32 input and complex128 for float64. Differentiable.
`rx, ry, rz(theta)`; `rot(phi, theta, omega) = rz(omega) @ ry(theta) @ rz(phi)`;
`axis_angle(v (...,3))` = `cos(|v|/2) I - i sin(|v|/2) (v/|v|).sigma`, equal to I at v=0 with FINITE gradient there
(compute with `|v| = sqrt(|v|^2 + eps)`-free formula: use `sinc`-style expression, e.g. `sin(t/2)/t` via `torch.where` on small t with series `1/2 - t^2/48`);
`matrix(name, dtype=torch.complex128) -> (2,2) or (4,4)` for constant gates "H","X","Y","Z","S","Sdg","CNOT","CZ".
Two-qubit matrices use basis order |q0 q1> with q0 the first listed wire (PennyLane convention).

### hqlab/sim/state.py
| Name | Signature |
|---|---|
| `zero_state` | `(batch, n_qubits, dtype=torch.complex64, device=None) -> (B,2,...,2)` |
| `apply_1q` | `(state, U, q)`; U `(2,2)` or `(B,2,2)`; uses movedim + einsum pattern `'b...j,bij->b...i'` (expand unbatched U) |
| `apply_2q` | `(state, U, q0, q1)`; U `(4,4)` or `(B,4,4)` |
| `apply_cnot` | `(state, control, target)`; index-based (no matmul) |
| `apply_cz` | `(state, q0, q1)`; sign flip on the |11> slice |
All return new tensors (no in-place ops on inputs; must be autograd-safe).

### hqlab/sim/measure.py
| Name | Signature | Behaviour |
|---|---|---|
| `probs` | `(state, wires=None) -> (B, 2**k)` real | marginal over `wires` in the given order (first = MSB); None = all wires |
| `expval_z` | `(state, q) -> (B,)` | `p0 - p1` |
| `expval_x`, `expval_y` | `(state, q) -> (B,)` | rotate basis (H, or Sdg then H) then expval_z |
| `bloch` | `(state) -> (B, n, 3)` | per qubit (X, Y, Z) |
| `basis_probs` | `(state, basis: str) -> (B, 2**n)` | basis in "X","Y","Z": rotate EVERY qubit to that basis, return full-register probs |
| `sample_counts` | `(probs (B,K), shots: int, generator=None) -> (B,K) int64` | multinomial via sequential conditional binomials: `remaining=shots`, `cum=0`; for k in 0..K-2: `p = clamp(probs[:,k]/clamp(1-cum, min=1e-30), 0, 1)`; `n_k = torch.binomial(remaining.double(), p.double(), generator=generator)`; ...; last bin gets the remainder. Works on CPU; move probs to CPU float64 first. |
| `expvals_from_counts` | `(counts (B,2**n), n, shots) -> (B,n)` | per-qubit `(count(bit=0) - count(bit=1)) / shots` |

### hqlab/backends
`get_backend(name: str, **options) -> Backend`; names: `"torchsim"` -> `TorchSimBackend(dtype=torch.complex64, device="cpu")`,
`"pennylane"` -> `PennyLaneBackend(device_name="default.qubit", diff_method="backprop", dtype=torch.complex128)`.
Options are forwarded as keyword arguments; `dtype` may be a torch dtype or a string `"complex64"`/`"complex128"`. Unknown name -> `ValueError`.

`Backend` (abstract) methods:
| Method | Behaviour |
|---|---|
| `state(circuit, data (B, n_data), weights (n_weights,)) -> (B, 2**n) complex` | final statevector |
| `execute(circuit, data, weights, shots=None, generator=None) -> (B, out_dim) real` | exact readout if `shots is None`; else sampled (no grad). Readouts: `z` -> `[<Z_0>,...,<Z_{n-1}>]`; `bloch` -> per qubit `[<X_i>,<Y_i>,<Z_i>]` flattened so column `3*i + k`; `probs` -> full-register probabilities. |

Rules for both backends:
- Data/weights are cast to the real dtype matching the backend complex dtype (float32 for complex64, float64 for complex128); output is that real dtype. `B = data.shape[0]` even when `n_data == 0` (pass `torch.zeros(B, 0)`).
- One simulator call per minibatch: the whole batch is simulated together (torchsim: batched tensors; PennyLane: parameter broadcasting).
- Shot sampling (`shots` int): z -> `sample_counts(basis_probs(state,"Z"))` then `expvals_from_counts`; bloch -> sample basis X, then Y, then Z (in that order, each a full-register `sample_counts` call with the same generator) and interleave per qubit; probs -> `counts / shots`. Output dtype as in the exact path.
- torchsim op mapping: RX/RY/RZ/Rot/AxisAngle via gates.* with per-row parameters (data-sourced params are (B,), weight/const are scalars -> unbatched matrix); H/X/Y/Z via `gates.matrix`; CNOT/CZ via `apply_cnot`/`apply_cz`. `device` option moves computation to that device.
- PennyLane backend: build `qml.QNode` on `qml.device(device_name, wires=n)` with `interface="torch"`, the given `diff_method`; cache QNodes per (id(circuit), readout kind). Gate map: RX/RY/RZ/Rot -> same-name qml ops; AxisAngle -> `qml.QubitUnitary(gates.axis_angle(v), wires)`; H/X/Y/Z -> Hadamard/PauliX/PauliY/PauliZ; CNOT/CZ. `state()` uses `qml.state()`; exact z/bloch use `qml.expval` of PauliZ/PauliX/PauliY; probs use `qml.probs(wires=range(n))`. Expand unbatched outputs to B rows. For shots: compute `state()` with PennyLane, then use the same measure.* sampling as torchsim.

## Expected values
- `make_run_id({"experiment":"E2","variant":"q-reup","seed":3}, now=datetime(2026,11,27,10,12,5))` == `"E2-q-reup-s3-20261127T101205"`
- `patches3s3` on MNIST: x shape `(N, 100, 9)`, positions shape `(100, 2)`
- `downsample(arange(16).reshape(1,4,4), 2)` == `[[2.5, 4.5, 10.5, 12.5]]`

## Constraints
- Style: see `AGENTS.md`. Type hints, docstrings with shapes, `logging` not print in library code (run.py may print).
- Allowed libraries: torch, torchvision, numpy, scipy, scikit-learn, pennylane, PyYAML, stdlib.
- Encoding: ASCII source files, utf-8 when writing YAML/JSON.
- Performance: torchsim forward+backward on a 4-qubit, 4-layer strong circuit with batch 64 (complex64) must run 200 iterations in under 10 s on CPU (see test).

## Harness check
```
.venv\Scripts\python -c "import torch, torchvision, pennylane, yaml, sklearn; print(torch.__version__, pennylane.__version__)"
.venv\Scripts\python -c "import torchvision; d=torchvision.datasets.MNIST('data/raw', train=True, download=False); f=torchvision.datasets.FashionMNIST('data/raw', train=False, download=False); assert len(d)==60000 and len(f)==10000"
.venv\Scripts\python -c "import pennylane as qml, torch; dev=qml.device('default.qubit', wires=2); q=qml.QNode(lambda x: (qml.RY(x, wires=0), qml.expval(qml.PauliZ(0)))[1], dev, interface='torch', diff_method='backprop'); print(q(torch.tensor([0.1, 0.2])))"
.venv\Scripts\python -m pytest --version
```

## Acceptance
```
.venv\Scripts\python -m pytest tests/test_m1_skeleton.py tests/test_m2_data.py tests/test_m3_torchsim.py -q -x
```

## Report
Keep `{{REPORT_PATH}}` updated as you go (it is created for you). Finish it with:
files changed; commands run with pass/fail; every deviation from this spec
(including character or naming choices); open questions; anything you
suspect is wrong in the spec or tests (report it, do not edit read-only files).
