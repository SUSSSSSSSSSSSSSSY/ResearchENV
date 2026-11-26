# Spec: Unit C - RL module with quantum critic (M9), density-matrix noise and Qiskit hardware path (M10)

## Goal and context
Third and last build unit of `hqlab`, a thesis research environment that compares hybrid quantum-classical
models against matched classical twins. Units A and B delivered config/run folders, data, circuit IR,
torchsim and PennyLane backends, `QuantumLayer` + masked-MLP twins, the model registry, staged trainer,
eval/stats/results and diagnostics, and `run.py` / `hqlab.pipeline.run_experiment`. This unit adds:
(M9) a deterministic A2C loop on Gymnasium CartPole with an `actor_critic` model whose critic has a quantum
slot (needed for experiment E5: does a quantum critic help?), and RL rows in the results file; (M10) a
differentiable density-matrix backend with depolarizing and readout noise (needed for E4 noisy runs), plus
Qiskit export, transpiled depth reports, Aer noisy simulation, readout-error mitigation and an IBM Runtime
runner that is never contacted by tests (needed for E6).

## Triage
- Leverage estimate: ~1400 code lines / ~230 spec lines = 6
- Delegated part: every file under Files.
- Kept by Claude: tests, configs (base.yaml `rl:` section, E5 config), docs, review, calibration runs.

## Decisions
- Scope: M9 and M10 in full; E5-specific critic designs beyond the generic dressed critic stay open (source: user chose stubs for E2-E5 architectures; M9 needs a working quantum critic)
- Hardware: offline (export, fake-backend transpilation, Aer noise) + IBM-ready runner reading `QISKIT_IBM_TOKEN`, never run in tests (source: user)
- Noise model of the density backend: after every gate, a single-qubit depolarizing channel with probability p on each wire the gate acts on (PennyLane `DepolarizingChannel` convention: rho -> (1-p) rho + p/3 (X rho X + Y rho Y + Z rho Z)); readout noise = each measured bit flips with probability q in the measurement basis, so single-qubit Pauli expectations scale by (1 - 2q) and probabilities pass through the tensored confusion matrix [[1-q, q], [q, 1-q]] (source: default)
- Qubit mapping to Qiskit: hqlab wire i -> Qiskit qubit i; Qiskit bitstrings / statevector indices are little-endian, so they are bit-reversed when converted back (source: default)
- RL value scaling: critic value = `rl.value_scale` * head(...) for both variants (source: default)
- Finite-shot critic (`quantum_shots`): forward values carry shot noise, gradients are exact (straight-through, implemented in unit B's QuantumLayer) (source: default)

## Files
- Create: `hqlab/rl/__init__.py` (exports `make_env`, `train_a2c`, `run_rl`), `hqlab/rl/a2c.py`, `hqlab/rl/envs.py`
- Create: `hqlab/models/actor_critic.py` (registered as `actor_critic`; import it from `hqlab/models/__init__.py`)
- Create: `hqlab/sim/noise.py` (`noise_model_name`, density-matrix primitives)
- Create: `hqlab/backends/density.py` (`DensityMatrixBackend`, registered in `get_backend` as `"density"`)
- Create: `hqlab/backends/qiskit_backend.py`
- Modify: `hqlab/backends/__init__.py` (register `density`), `hqlab/models/__init__.py` (import actor_critic; `build_model` passes `backend_options` for `density` = `{"dtype": ..., "depolarizing": noise.depolarizing or 0, "readout": noise.readout or 0}`), `hqlab/pipeline.py` (dispatch `task: rl`; `noise_model` column via `noise_model_name(cfg["backend"]["noise"])`)

## Read-only
- `tests/conftest.py`
- `tests/test_m1_skeleton.py`
- `tests/test_m2_data.py`
- `tests/test_m3_torchsim.py`
- `tests/test_m4_layers.py`
- `tests/test_m5_trainer.py`
- `tests/test_m6_eval_stats.py`
- `tests/test_m7_diagnostics.py`
- `tests/test_pipeline.py`
- `tests/test_m9_rl.py`
- `tests/test_m10_noise_hw.py`
- `configs/base.yaml`
- `configs/experiments/E0_dressed.yaml`
- `configs/experiments/E5_critic.yaml`
- `AGENTS.md`

## Out of scope
- E2-E4 model architectures (stubs stay), hypothesis cards, docs, notebooks.
- Any network access; IBM runner code paths beyond construction are not executed.
- No new dependencies; no changes to configs or tests.

## Verified environment facts
- Inside the Codex sandbox, pytest's default temp directory can fail with `WinError 5`; use `--basetemp .delegate/runs/pytest-tmp-c` for your own runs (acceptance runs outside the sandbox). `test_git_info_outside_repo` may fail only under such a basetemp; expected.
- gymnasium 1.4.0: `gym.make("CartPole-v1")`, `reset(seed=...)` returns (obs float32 (4,), info); `action_space` Discrete(2); episodes truncate at 500 steps (verified: probe)
- qiskit 2.6.2, qiskit-aer 0.18.4, qiskit-ibm-runtime 0.52.1. `from qiskit_ibm_runtime.fake_provider import FakeManilaV2, FakeBrisbane` work offline; FakeManilaV2 has 5 qubits (basis cx, rz, sx, x, ...), FakeBrisbane 127 qubits (basis ecr, rz, sx, x, ...); `transpile(qc, backend, optimization_level=1, seed_transpiler=0)` is deterministic (verified: probe; a 4-qubit CNOT ring + RY transpiled to depth 10 on FakeManilaV2 and 24 on FakeBrisbane)
- Qiskit is little-endian: `QuantumCircuit(2).x(0)` gives `Statevector` [0, 1, 0, 0] (verified: probe)
- Qiskit `RZGate(l)` = diag(e^{-il/2}, e^{il/2}), same as PennyLane `RZ`; `RX`, `RY` same convention; `qml.Rot(a,b,c)` = RZ(c) RY(b) RZ(a), i.e. Qiskit `rz(a); ry(b); rz(c)` in circuit order (verified: matrix probes in unit A/B)
- PennyLane `default.mixed` supports `qml.DepolarizingChannel(p, wires)` and `qml.BitFlip(p, wires)` with the torch interface (used by the read-only test as the reference)
- Unit B's `QuantumLayer` already implements straight-through shots and `set_shots`; `build_model` swaps every QuantumLayer (any depth) for its twin with generator seed `seed * 7919 + k` (verified: unit B tests)

## Interfaces

### hqlab/sim/noise.py
- `noise_model_name(noise: dict | None) -> str | None`: None or all-zero -> None; parts in order `depolarizing_p{p}` then `readout_p{q}` joined by `_`, numbers formatted with `f"{x:g}"` (0.01 -> `0.01`); a zero or missing entry is omitted.
- density-matrix helpers as needed (apply unitary U rho U^dagger on axes, depolarizing channel, readout confusion).

### hqlab/backends/density.py
`DensityMatrixBackend(dtype=torch.complex64, device="cpu", depolarizing=0.0, readout=0.0)`; `get_backend("density", **opts)`.
Same API as other backends plus `density(circuit, data, weights) -> (B, 2**n, 2**n)` (after gates and depolarizing, before readout noise).
- `execute(circuit, data, weights, shots=None, generator=None)`: exact readouts include readout noise: z -> `(1-2q) * <Z_i>`; bloch -> `(1-2q) * <X_i>, <Y_i>, <Z_i>`; probs -> tensored confusion applied to the diagonal. Shots: sample counts (unit A's `measure.sample_counts`) from the noisy basis probabilities (basis rotation for bloch as in torchsim: X, then Y, then Z), same output conventions as torchsim.
- `state()` raises `NotImplementedError` (mixed states).
- Differentiable w.r.t. data and weights (autograd). Batched over B (one call per minibatch). Practical up to ~10 qubits.
- Noise is per gate application: for every op, after the gate, depolarize each wire in `op.wires` with probability `depolarizing`.

### hqlab/backends/qiskit_backend.py
| Name | Signature | Behaviour |
|---|---|---|
| `to_qiskit` | `(circuit, data_row (n_data,), weights (n_weights,), measure=False, basis="Z") -> QuantumCircuit` | bound numeric parameters; RX/RY/RZ -> rx/ry/rz; Rot(a,b,c) -> rz(a), ry(b), rz(c); AxisAngle -> `UnitaryGate(gates.axis_angle(v).numpy())`; H/X/Y/Z -> h/x/y/z; CNOT -> cx; CZ -> cz. `measure=True` appends basis change (X: h; Y: sdg then h) on all qubits and `measure_all` |
| `transpile_report` | `(circuit, data_row, weights, backend="fake_brisbane", optimization_level=1, seed=0) -> dict` | keys: `backend` (name), `depth_logical` (`to_qiskit(...).depth()`), `depth`, `size`, `n_2q` (count of 2-qubit ops after transpilation), `ops` (dict name -> count, plain ints). Backends: `fake_brisbane` -> FakeBrisbane, `fake_manila` -> FakeManilaV2. Deterministic. |
| `depth_report` | `(model, backend="fake_brisbane", seed=0) -> DataFrame` | one row per QuantumLayer in `model.named_modules()`: `module` (its name), `n_qubits`, `layers`, `n_params`, `depth_logical`, `depth`, `size`, `n_2q`; data row ~ U(-1, 1) from `torch.Generator().manual_seed(seed)` passed through the encoder's `angles`, weights = the layer's current weights |
| `run_aer` | `(circuit, data (B,n_data), weights, shots, noise_backend=None, seed=0) -> Tensor (B, out_dim) float64` | per row and basis (z/probs: Z; bloch: X, Y, Z) build `to_qiskit(..., measure=True, basis)`; simulate with `AerSimulator(seed_simulator=seed)` (noise_backend None) or `AerSimulator.from_backend(fake)` (transpile with `seed_transpiler=seed`); convert counts to hqlab bit order; z/bloch -> per-qubit expectations; probs -> counts/shots. Run all circuits of a call in one `run` job. Deterministic for a seed. |
| `ReadoutMitigator` | `(confusions: list[np.ndarray 2x2])`, `.apply(probs (B, 2**n), clip=False) -> np.ndarray` | confusion k is column-stochastic `[[P(0|0), P(0|1)], [P(1|0), P(1|1)]]` for wire k; full matrix = kron in wire order (wire 0 most significant); apply = solve with the per-qubit inverses (tensored); `clip=True`: negative entries -> 0, rows renormalised to sum 1. Also `ReadoutMitigator.calibrate(n, noise_backend, shots, seed=0)` classmethod: prepare all-0 and all-1 circuits on Aer with the fake backend noise and estimate per-qubit confusions. |
| `IBMRunner` | `(backend_name, token_env="QISKIT_IBM_TOKEN", channel="ibm_quantum_platform", instance=None)` | raises `RuntimeError` mentioning `QISKIT_IBM_TOKEN` if the env var is missing/empty, BEFORE importing or contacting anything remote; otherwise stores settings; `.run(circuit, data, weights, shots) -> Tensor` uses `QiskitRuntimeService` + `SamplerV2` with transpilation to the device and returns readouts like `run_aer` (untested; keep it short and straightforward) |

### hqlab/models/actor_critic.py
`ActorCritic(cfg, feature_shape, n_actions)` registered as `actor_critic` (build_model passes `n_classes` = number of actions).
- `actor`: `nn.Sequential` MLP `obs_dim -> rl.actor_hidden (Tanh) -> n_actions` (logits). Built FIRST.
- `critic`: module with children `encoder` (`nn.Sequential`: Linear layers from obs_dim through `model.encoder_hidden` (ReLU) to `qlayer.in_dim`), `angle` (as in dressed, `model.angle_act`), `quantum` (QuantumLayer from `model.qlayer`), `head` (`Linear(out_dim, 1)`); input = `obs / rl.obs_scale`; value = `rl.value_scale * head(...)[:, 0]`.
- `forward(obs (B, obs_dim)) -> (logits (B, n_actions), value (B,))`.

### hqlab/rl
- `make_env(name, seed) -> gymnasium.Env` (`gym.make(name)`; seeds action space with `seed`).
- `train_a2c(cfg, run_dir=None) -> dict`:
  - `set_seed(cfg["seed"])`; model = `build_model(cfg, (obs_dim,), n_actions)`; `num_envs` envs, env k reset with seed `cfg["seed"] * 1000 + k` at the first reset (later resets unseeded, so the sequence is deterministic).
  - Actions sampled from `Categorical(logits)` with a dedicated `torch.Generator().manual_seed(cfg["seed"] + 17)` (use `torch.multinomial(probs, 1, generator=g)`).
  - Loop until `total_steps` env steps (summed over envs): collect `n_steps` per env; on `terminated` the bootstrap value is 0, on `truncated` bootstrap with V(final obs); auto-reset finished envs; n-step returns; advantages = returns - values (detached); loss = actor `-(logp * adv).mean() - entropy_coef * entropy.mean()` + `value_coef * ((returns - values)**2).mean()`; one Adam optimizer with groups `actor` (lr_actor), `critic` (lr_critic: critic params outside the quantum slot) and `quantum` (lr_quantum: QuantumLayer weights or twin params); `clip_grad_norm_(max_grad_norm)`.
  - If `backend.shots` is set, call `set_shots` on QuantumLayers with `torch.Generator().manual_seed(cfg["seed"] + 23)` before training (straight-through training) and keep shots during evaluation.
  - Every `log_every` steps (and at the end) append a row to `history` / `run_dir/metrics.csv`: `step, episodes, episode_return_mean` (mean of episodes finished since the last row, NaN if none), `td_error_var` (variance of advantages in the window, ddof 0), `actor_loss, critic_loss, entropy` (window means), `circuit_evals` (cumulative), `elapsed_time_s`.
  - Final greedy evaluation: `eval_episodes` episodes on a fresh env with reset seeds `10_000 + cfg["seed"] * 100 + k`, argmax actions, returns list `eval_returns` (floats).
  - Returns `{"eval_returns", "mean_return" (mean of eval_returns), "return_std" (ddof 0), "history", "steps", "wall_clock_s", "circuit_evals", "episodes"}`; saves `run_dir/checkpoints/final.pt` when run_dir is given.
- `run_rl(cfg, run_dir) -> dict` used by `pipeline.run_experiment` when `cfg["task"] == "rl"`: calls `train_a2c`, writes `summary.json`, returns the summary.
- `pipeline.run_experiment` for RL: same pre-registration gate and run folder; results row with `mean_return`, `return_std`, `epochs_run` = None, `test_acc` etc. None, `dataset` = env name, `subset` None, params columns as for classifiers computed on the actor-critic model (`params_slot` = quantum slot of the critic), `circuit_evals`, `wall_clock_s`, `backend`, `shots`, `noise_model`.

## Expected values
- `noise_model_name({"depolarizing": 0.01, "readout": 0.02})` == `"depolarizing_p0.01_readout_p0.02"`.
- Readout noise q: single-qubit expectation factor (1 - 2q); q = 0.05 -> 0.9.

## Constraints
- Style: `AGENTS.md`.
- Allowed libraries: torch, numpy, scipy, pandas, gymnasium, pennylane, qiskit, qiskit-aer, qiskit-ibm-runtime, stdlib.
- Determinism: same config + seed -> identical metrics (except time columns) and identical eval returns (CPU).
- Performance: the full test suite should finish in under ~15 minutes on this CPU; `test_a2c_learns_cartpole_with_mlp_critic` (2 x 50k steps) must not take more than ~5 minutes - vectorise the env loop over envs, no per-env model calls.
- If `test_a2c_learns_cartpole_with_mlp_critic` fails with the configured hyperparameters despite a correct A2C, report the observed returns instead of changing configs.

## Harness check
```
.venv\Scripts\python -m pytest tests/test_m1_skeleton.py tests/test_m3_torchsim.py tests/test_m4_layers.py -q -x
.venv\Scripts\python -c "import gymnasium as gym; e=gym.make('CartPole-v1'); o,_=e.reset(seed=0); assert o.shape==(4,)"
.venv\Scripts\python -c "from qiskit_ibm_runtime.fake_provider import FakeManilaV2, FakeBrisbane; from qiskit_aer import AerSimulator; AerSimulator.from_backend(FakeManilaV2()); print(FakeBrisbane().num_qubits)"
.venv\Scripts\python -c "import pennylane as qml, torch; d=qml.device('default.mixed', wires=1); f=qml.QNode(lambda: (qml.Hadamard(0), qml.DepolarizingChannel(0.1, wires=0), qml.BitFlip(0.05, wires=0), qml.expval(qml.PauliX(0)))[-1], d, interface='torch'); print(f())"
```

## Acceptance
```
.venv\Scripts\python -m pytest tests -q -x
```

## Report
Keep `{{REPORT_PATH}}` updated as you go (it is created for you). Finish it with:
files changed; commands run with pass/fail; every deviation from this spec
(including character or naming choices); open questions; anything you
suspect is wrong in the spec or tests (report it, do not edit read-only files).
