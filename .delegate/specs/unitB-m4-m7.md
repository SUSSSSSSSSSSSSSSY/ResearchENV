# Spec: Unit B - QuantumLayer + twins, models, staged trainer, eval/stats/results, diagnostics, full run.py (M4-M7)

## Goal and context
Second unit of `hqlab`, a research environment where every hybrid quantum-classical model is trained and
compared against a matched classical twin under identical conditions (thesis code for a PhD researcher).
Unit A delivered config/run folders, data, the circuit IR (`hqlab.sim.circuit`), torchsim and PennyLane
backends (`hqlab.backends.get_backend`). This unit adds: the `QuantumLayer` API with encoders, ansatze,
readouts and exact-parameter-count classical twins (M4); the model registry with the `dressed` and
`vector_dressed` models and documented stubs (M4); the staged trainer (M5); evaluation, shot sweeps,
statistics and the results parquet (M6); diagnostics (M7); and the full `run.py` pipeline with the
pre-registration gate. Unit C (RL, noise, Qiskit) builds on these names, so they are binding.

## Triage
- Leverage estimate: ~2200 code lines / ~330 spec lines = 6.7
- Delegated part: every file under Files.
- Kept by Claude: tests, configs, hypothesis cards, docs/DESIGN.md and docs/MODELS.md prose, review, the E0 runs.

## Decisions
- Twin matching -> masked MLP: exact trainable count == circuit params; `twin.mode: closest` = plain MLP with closest count (source: user)
- E2-E5 model architectures -> registered stubs raising `NotImplementedError` whose message contains `docs/MODELS.md` (source: user)
- Classical compressor ("dense64") -> model module `encoder`: flatten -> Dense(64) ReLU -> Dense(qlayer.in_dim), from `model.encoder_hidden` (source: user)
- Hypothesis cards -> `run.py` refuses final seeds (< 100) unless `hypotheses/<experiment>.md` is committed and unchanged, and tracked code is clean (source: user + default)
- Module names of dressed models: `encoder`, `angle`, `quantum`, `head`; the spec's `freeze: [encoder]` refers to these names (source: default)
- Twin params use `lr_quantum` by default (`train.twin_lr: quantum`), so only the module changes between variants (source: default)
- Twin initialisation uses its own generator so classical parts are initialised identically in both variants (source: default)
- Shots in forward: value = sampled, gradient = exact (straight-through), so finite-shot training is possible (source: default)
- Test predictions saved as `test_preds.npz` (idx, y_true, y_pred, probs) instead of `.npy` (source: default)
- Early stopping: per stage, strict improvement of `val_loss`, `patience` epochs (source: default)

## Files
- Create: `hqlab/layers/__init__.py` (exports `QuantumLayer`, `build_circuit`, `count_trainable`)
- Create: `hqlab/layers/encoders.py`, `hqlab/layers/ansatze.py`, `hqlab/layers/quantum.py`, `hqlab/layers/twin.py`
- Create: `hqlab/models/__init__.py` (exports `MODELS`, `register_model`, `build_model`, `quantum_layers`), `hqlab/models/dressed.py`, `hqlab/models/stubs.py`
- Create: `hqlab/train/__init__.py` (exports `Trainer`, `resolve_stages`, `set_seed`), `hqlab/train/trainer.py`
- Create: `hqlab/eval/__init__.py` (exports `evaluate`, `shot_sweep`, `confusion_matrix`, `per_class_f1`, `expected_calibration_error`, `pair_accuracy`, `set_shots`), `hqlab/eval/metrics.py`, `hqlab/eval/shots.py`
- Create: `hqlab/stats/__init__.py` (exports `mcnemar_test`, `holm`, `welch_t`, `mann_whitney`, `bootstrap_ci`, `paired_bootstrap_diff`, `compare_variants`, `compare_returns`), `hqlab/stats/tests.py`, `hqlab/stats/compare.py`
- Create: `hqlab/results.py`
- Create: `hqlab/diagnostics/__init__.py` (exports `grad_variance`, `barren_plateau_probe`, `bloch_lengths`, `count_circuit_evals`), `hqlab/diagnostics/gradients.py`, `hqlab/diagnostics/bloch.py`
- Create: `hqlab/pipeline.py`
- Modify: `run.py` (full pipeline; keep `--dry-run` behaviour from unit A)
- The `hqlab/__init__.py` files of the subpackages exist already (empty); fill them as above.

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
- `configs/base.yaml`
- `configs/experiments/E0_dressed.yaml`
- `hypotheses/E0.md`
- `AGENTS.md`

## Out of scope
- RL, density-matrix noise backend, Qiskit (unit C). Architectures of patch/tree models (stubs only).
- No changes to unit A modules except bug fixes required by the tests (report each one).
- No new dependencies; no docs files (Claude writes docs/).

## Verified environment facts
- Inside the Codex sandbox, pytest's default temp directory can fail with `WinError 5`; for your own runs use `--basetemp .delegate/runs/pytest-tmp-b` (the final acceptance runs outside the sandbox). `test_m1_skeleton.py::test_git_info_outside_repo` needs a temp dir outside the repo, so it may fail only under such a basetemp; that is expected (verified: unit A run report).
- Everything listed in unit A's spec still holds (torch 2.11 CUDA, PennyLane 0.45.1, data in `data/raw`).
- Unit A interfaces are implemented and pass `tests/test_m1_skeleton.py tests/test_m2_data.py tests/test_m3_torchsim.py` (verified: pytest after unit A review).
- `qml.StronglyEntanglingLayers(w (L,n,3))` decomposes, per layer l, into `Rot(*w[l,i])` on each wire i in order, then `CNOT(i, (i+r) % n)` for i in 0..n-1 with `r = l % (n-1) + 1`; no CNOTs for n = 1 (verified: decomposition probe for n = 1, 2, 3, 5)
- statsmodels `mcnemar(table, exact=True)` statistic = min(b, c), binomial p; `exact=False, correction=True` statistic = (|b-c|-1)^2/(b+c), chi2(1) p (verified: probe, table [[50,12],[4,34]] -> exact p 0.0768127, chi2 p 0.0801183)
- `multipletests(p, method="holm")[1]` gives Holm-adjusted p-values (verified: [0.01,0.04,0.03] -> [0.03,0.06,0.06])
- `scipy.stats.bootstrap(..., method="percentile")`, `ttest_ind(equal_var=False)`, `mannwhitneyu(alternative="two-sided")` available (verified: probe)
- pandas 3.1 + pyarrow 26 write/read parquet (verified: installed versions)
- Masked-MLP counts (in i, out o, hidden h): h = 0 -> i*o + o; h >= 1 -> h*(i+o+1) + o. Examples: (4,4,target 48) masked -> h 5, 49 total; (9,3,18) masked -> h 2, 29 (verified: brute-force script)

## Interfaces

### hqlab/layers/encoders.py
`Encoder` objects with `name`, `in_dim(n) -> int`, `n_data(n) -> int`, `angles(x (B,in_dim)) -> (B, n_data)`
(differentiable), `ops(n, data_offset=0) -> list[Op]`. `ENCODERS: dict[str, Encoder]`, `get_encoder(name)` (unknown -> ValueError).
| name | in_dim | angles | ops on wire i |
|---|---|---|---|
| angle_y | n | x | RY(D(i)) |
| euler3 | 3n | x | RX(D(3i)), RY(D(3i+1)), RZ(D(3i+2)) |
| axis_angle | 3n | x | AxisAngle(D(3i), D(3i+1), D(3i+2)) |
| bloch_state | 3n | per qubit (theta_i, phi_i) with theta = atan2(rho, z), rho = sqrt(x^2+y^2), phi = atan2(y, x); n_data = 2n, layout [theta_0, phi_0, theta_1, ...] | RY(D(2i)), RZ(D(2i+1)) |
`bloch_state` must have finite gradients when (x, y) = (0, 0) (use the double-`torch.where` trick for rho and phi).
For bloch_state the encoder-only state has Bloch vector v/|v|.

### hqlab/layers/ansatze.py
`Ansatz` objects with `n_weights(n, layers) -> int` and `layer_ops(n, l, weight_offset) -> list[Op]`; `ANSATZE`, `get_ansatz(name)`.
- `strong`: 3n weights per layer; layer l: `Rot(W(o+3i), W(o+3i+1), W(o+3i+2))` on each wire i, then CNOT ring as in StronglyEntanglingLayers (fact above). Weight index = l*3n + 3i + k (same as `w.reshape(L, n, 3)`).
- `hardware_efficient`: n weights per layer; `RY(W(o+i))` on each wire, then `CNOT(i, i+1)` for i in 0..n-2.
- `qcnn_pool`: registered; `n_weights` and `layer_ops` raise `NotImplementedError("qcnn_pool: architecture to be specified for E4, see docs/MODELS.md")`.

### hqlab/layers/quantum.py
`build_circuit(n_qubits, layers, encoder, ansatz, readout, reupload=False) -> Circuit`: without reupload: encoder ops once, then all layers; with reupload: before every layer, the same encoder ops (same data indices).

```python
class QuantumLayer(nn.Module):
    def __init__(self, n_qubits, layers, encoder, ansatz, readout, reupload=False, backend="torchsim",
                 shots=None, init="uniform", backend_options=None, twin_mode="masked", twin_activation="tanh"): ...
```
| Member | Behaviour |
|---|---|
| `in_dim`, `out_dim`, `n_params`, `circuit`, `n_qubits`, `layers` | attributes; `n_params == weights.numel()` |
| `weights` | `nn.Parameter`, float32, shape `(n_params,)`, initialised by `reset_parameters(init)` with the global torch RNG at construction |
| `reset_parameters(init, generator=None)` | `uniform`: U(0, 2*pi); `near_identity`: N(0, 0.01^2) |
| `backend` | `get_backend(backend, **(backend_options or {}))`; not an nn.Module attribute that state_dict saves |
| `forward(angles (B,in_dim)) -> (B,out_dim)` float32 | `encoder.angles` then backend.execute; increments `self.circuit_evals += B` (int, starts at 0) unless `classical_mode`. If `shots` is set: when grad is enabled, return `exact + (sampled - exact).detach()` (straight-through); otherwise return `sampled`. Shots use `self.shot_generator`. |
| `set_shots(shots, generator=None)` | sets `self.shots` and `self.shot_generator` |
| `twin(generator=None) -> MaskedMLP` | `MaskedMLP(in_dim, out_dim, n_params, mode=twin_mode, activation=twin_activation, generator=generator)` |
| `classical_mode` | bool, default False. When True, forward routes to `self.stage_twin` (created on first use via `twin(generator=torch.Generator().manual_seed(0))`, registered as a submodule only while in use) and does not count circuit evals. Set via `set_classical_mode(flag)`; leaving classical mode deletes `stage_twin`. |
| `encoder_bloch_vectors(angles) -> (B, n, 3)` | exact Bloch vectors of the encoder-only circuit (no ansatz) |
| `bloch_vectors(angles) -> (B, n, 3)` | exact Bloch vectors after the full circuit |
QuantumLayer must also be constructible with `backend="pennylane"`; `load_state_dict` between backends works (only `weights` in state_dict).

### hqlab/layers/twin.py
`choose_hidden(in_dim, out_dim, target, mode) -> (hidden, count)`:
- `masked`: among h >= 0 with count(h) >= target choose the smallest count (tie -> smaller h).
- `closest`: among h >= 0 choose the smallest |count(h) - target| (tie -> smaller count, then smaller h). Search h up to `target + 2`.
```python
class MaskedMLP(nn.Module):
    def __init__(self, in_dim, out_dim, target_params, mode="masked", activation="tanh", generator=None): ...
```
- h = 0: `y = tanh(x W^T + b)`; h >= 1: `y = tanh(act(x W1^T + b1) W2^T + b2)`; act in {tanh, relu}.
- Parameter names: h = 0 -> `fc.weight`, `fc.bias`; h >= 1 -> `fc1.weight`, `fc1.bias`, `fc2.weight`, `fc2.bias`.
- Init: every weight/bias ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in)) drawn with `generator` (global RNG if None).
- masked mode: `s = count - target` entries are masked. Let the weight entries be the concatenation of the flattened weight matrices (`fc1.weight` then `fc2.weight`, or `fc.weight`), `n_w` of them, and the bias entries the concatenation of the biases (`fc1.bias` then `fc2.bias`, or `fc.bias`), `n_b` of them. Mask the weight positions `torch.randperm(n_w, generator=torch.Generator().manual_seed(0))[:min(s, n_w)]`; if `s > n_w`, also mask the bias positions `torch.randperm(n_b, generator=torch.Generator().manual_seed(1))[:s - n_w]`. Masks are bool buffers (True = trainable); masked entries are set to 0 at init and the forward multiplies each parameter by its mask, so their gradients are exactly 0.
- `hidden`, `n_trainable` (int), `full_params`, `masks() -> dict[param_name, BoolTensor]` (only for masked parameters; empty dict in closest mode), `is_twin = True`.
`count_trainable(module) -> int`: sum over parameters with `requires_grad` (`numel`), except that parameters owned by a MaskedMLP count `mask.sum()` instead.

### hqlab/models
`MODELS: dict[str, callable]`, `register_model(name)` decorator, `quantum_layers(model) -> list[(name, QuantumLayer)]`.
`build_model(cfg: dict, feature_shape: tuple, n_classes: int) -> nn.Module`:
1. `torch.manual_seed(cfg["seed"])`, build the QUANTUM version via `MODELS[name](cfg, feature_shape, n_classes)`.
2. If `cfg["model"]["quantum"]` is False: walk `named_modules()` in order; replace the k-th QuantumLayer (k = 0, 1, ...) at its attribute path by `layer.twin(generator=torch.Generator().manual_seed(cfg["seed"] * 7919 + k))`.
QuantumLayer arguments come from `cfg["model"]["qlayer"]` and `cfg["model"]["twin"]` and backend from `cfg["backend"]` (`name`, `shots`, and `backend_options` = `{"dtype": backend.dtype}` for torchsim, `{"device_name": pennylane_device, "diff_method": pennylane_diff_method, "dtype": backend.dtype}` for pennylane).
`dressed` (`hqlab/models/dressed.py`): children in this order: `encoder` = `nn.Sequential` of `Linear`/`ReLU` from `prod(feature_shape)` through `encoder_hidden` widths to `qlayer.in_dim` (no activation after the last Linear); `angle` = module applying `angle_act` (`tanh_pi_2`: tanh(x)*pi/2, `tanh_pi`: tanh(x)*pi, `none`: identity); `quantum` = QuantumLayer; `head` = `Linear(out_dim, n_classes)`. Input flattened with `x.flatten(1)`. Returns logits.
`vector_dressed`: the same class; raises `ValueError` unless the encoder is euler3, axis_angle or bloch_state.
Stubs registered: `patch_kernel`, `patch_experts`, `tree_measured`, `tree_coherent`, `tree_fractal`: raise `NotImplementedError(f"model '{name}' is a stub: its architecture is specified in docs/MODELS.md before E<k>")`.

### hqlab/train
`set_seed(seed, deterministic=True)`: python `random`, numpy, torch (CPU and CUDA) seeds; `torch.use_deterministic_algorithms(True, warn_only=True)`; sets env `CUBLAS_WORKSPACE_CONFIG=:4096:8` if unset.

`resolve_stages(stages: list[dict]) -> list[dict]`: each output has `name` (default `f"stage{k}"`), `epochs`, `lr`, `lr_quantum`, `freeze` (list, default []), `quantum` (default True), `init_quantum` (default None). `lr` / `lr_quantum` missing -> inherit from the previous resolved stage; first stage defaults `lr = 1e-3`, `lr_quantum = lr`. Then multiply both by `lr_scale` if present.

`Trainer(model, data: DataSplits, cfg: dict, run_dir: Path | None, device="cpu")`:
- `make_optimizer(stage) -> Optimizer` with param groups `{"name": "classical", "lr": lr}` and `{"name": "quantum", "lr": lr_quantum}` (omit a group if empty). Quantum group = `weights` of QuantumLayers, plus all params of MaskedMLP slots (twins swapped in by build_model, and `stage_twin` of a QuantumLayer in classical mode) when `train.twin_lr == "quantum"`. Only params with `requires_grad`. `adam` -> `torch.optim.Adam`, `sgd` -> `SGD(momentum=0.9)`.
- `on_stage_start`: optional callable `(stage_index, stage, model)` called at the start of each stage BEFORE `init_quantum` / freezing / classical mode are applied.
- `fit() -> dict`:
  1. `grad_var_init = grad_variance(model, fixed_batches)` if `diagnostics.grad_var` (dict per top-level child); `fixed_batches` = first `diagnostics.grad_var_batches` minibatches of a permutation from `torch.Generator().manual_seed(seed + 1)` over the train split.
  2. Data order: one `torch.Generator().manual_seed(cfg["seed"])`; every epoch `perm = torch.randperm(N, generator=g)`; batches `x[perm[i:i+batch]]` (no DataLoader).
  3. For each resolved stage: hook; `init_quantum` -> `reset_parameters` on every QuantumLayer with `torch.Generator().manual_seed(seed + 31 * stage_index)`; `freeze` names -> top-level children `requires_grad_(False)`; `quantum: False` -> `set_classical_mode(True)` on every QuantumLayer; new optimizer; train epochs; after the stage undo freeze/classical mode and save `checkpoints/stage{k}_{name}.pt` = `{"model": state_dict, "stage": k, "epoch": global_epoch}`.
  4. Loss: cross-entropy on logits; if the model returns a dict, use `out["logits"]` and add `out.get("aux_loss", 0)`.
  5. After each epoch: validation loss/acc (eval mode, no grad), grad variance (if enabled) on `fixed_batches`, append one row to `history` and `metrics.csv` with columns `stage, stage_epoch, epoch, train_loss, train_acc, val_loss, val_acc, lr, lr_quantum, epoch_time_s, circuit_evals, grad_var_<child>...` (`circuit_evals` = circuit evaluations during that epoch, all causes). Track best val loss (strict `<`) -> `checkpoints/best.pt` (state_dict). Early stopping per stage when `train.early_stopping.patience` is set: stop the stage after `patience` epochs without strict improvement over the stage's best val loss.
  6. If `train.restore_best`: load `best.pt` weights (in memory if run_dir is None).
  7. Return `{"history", "epochs_run", "best_val_loss", "val_acc_best", "wall_clock_s", "circuit_evals", "grad_var_init", "epoch_time_s" (mean)}`.
- `predict(split_name) -> Tensor (N, n_classes)` logits, eval mode, batches of `eval.batch`.
- `run_dir=None` -> nothing written.

### hqlab/eval
`evaluate(model, split, n_classes, batch=1000, pairs=None, ece_bins=15, device="cpu") -> dict` with
`acc, loss (mean CE), y_pred (np.int64), probs (np.float32 softmax), confusion, f1, ece, pair_acc`.
`confusion_matrix(y, y_pred, C)` rows = true; `per_class_f1(y, y_pred, C)` = sklearn `f1_score(average=None, zero_division=0)`;
`expected_calibration_error(probs, y, bins=15)`: confidence = max prob, pred = argmax; bin b contains `edges[b] < conf <= edges[b+1]`
(edges = linspace(0,1,bins+1); conf == 0 goes to bin 0); ECE = sum_b (n_b/N) * |acc_b - mean_conf_b|.
`pair_accuracy(y, y_pred, pairs) -> {"a-b": acc over samples with y in {a,b} (None if none)}`; `evaluate` uses pairs only when `n_classes == 10`.
`set_shots(model, shots, seed_or_generator)` sets shots on every QuantumLayer.
`shot_sweep(model, split, shots_list, repeats, seed=0, batch=1000, subset=None, device="cpu") -> dict | None`:
None if the model has no QuantumLayer. Exact predictions first; then for each N and repeat r, generator
`torch.Generator().manual_seed(seed * 1_000_003 + N * 101 + r)`; predictions on the (first `subset`) images.
Returns `{"exact_acc": float, "per_shots": {N: {"acc_mean", "acc_std" (ddof 0), "flip_rate"}}}` where flip_rate =
mean over images and repeats of `pred != exact_pred`. Restores `shots=None` afterwards. Python floats, int keys.

### hqlab/stats
- `mcnemar_test(correct_a, correct_b, exact=None) -> {"b","c","statistic","pvalue","method"}`; b = a right & b wrong, c = a wrong & b right; `exact=None` -> exact iff b+c < 25; exact -> statistic min(b,c), p = min(1, 2*binom.cdf(min(b,c), b+c, 0.5)); chi2 -> (|b-c|-1)^2/(b+c), p = chi2.sf(stat, 1); b+c == 0 -> statistic 0.0, pvalue 1.0. method "exact"/"chi2". Must equal statsmodels to 1e-9 relative.
- `holm(pvalues) -> np.ndarray` (statsmodels-equal).
- `welch_t(a, b)`, `mann_whitney(a, b)` -> `{"statistic", "pvalue"}` (scipy-equal).
- `bootstrap_ci(x, statistic=np.mean, n_resamples=10000, confidence=0.95, seed=0) -> (low, high)` percentile method, `np.random.default_rng(seed)`; Python floats.
- `paired_bootstrap_diff(correct_a, correct_b, n_resamples=10000, confidence=0.95, seed=0) -> (diff, low, high)` resampling images jointly.
- `compare_variants(df, experiment, variant_a, variant_b, alpha=0.05) -> dict`: rows of `experiment` with `test_acc` not null; for every seed present in both variants (if several rows per (variant, seed), the last one), load both `predictions_path` npz, assert equal `idx`, McNemar on `y_pred == y_true`; Holm over the per-seed p-values. Returns `{"per_seed": DataFrame[seed, acc_a, acc_b, b, c, pvalue, pvalue_holm, significant], "n_seeds", "n_significant", "mean_a", "std_a", "mean_b", "std_b" (ddof 1, nan for 1 seed), "diff_ci": bootstrap_ci of per-seed acc_a - acc_b, "direction": "a>b" | "b>a" | "none" (sign of mean diff when n_significant >= ceil(0.8 * n_seeds), else "none")}`; seeds ascending.
- `compare_returns(df, experiment, variant_a, variant_b) -> {"welch", "mann_whitney", "mean_a", "std_a", "mean_b", "std_b", "n_a", "n_b"}` over the `mean_return` column (one value per run, ddof 1).

### hqlab/results.py
`COLUMNS: list[tuple[str, str]]` in this exact order (name, kind): run_id str, experiment str, variant str, is_quantum bool,
seed int, git_hash str, config_path str, dataset str, subset float, n_qubits int, circuit_layers int, params_classical int,
params_quantum int, params_slot int, backend str, shots int, noise_model str, epochs_run int, test_acc float, test_loss float,
val_acc_best float, ece float, label_flip_rate_1k float, grad_var_quantum_init float, mean_return float, return_std float,
wall_clock_s float, circuit_evals int, epoch_time_s float, predictions_path str, outcome str, created str.
All columns nullable (pandas nullable dtypes: `Int64`, `Float64`, `boolean`, `string`).
`append_result(row, path)`: unknown keys -> ValueError; missing -> null; read existing file if present, concat, write to a temp file then `os.replace`; parent dirs created.
`load_results(path) -> DataFrame` (columns in COLUMNS order). `set_outcome(path, experiment, outcome, variants=None)`: outcome in {"positive","negative","null"} else ValueError.

### hqlab/diagnostics
- `grad_variance(model, batches, loss_fn=None) -> {child_name: float}` for each top-level child with trainable params: for each batch compute gradients of `loss_fn(model(x), y)` (default cross-entropy; dict outputs use `logits`); per child, stack the flattened grads (MaskedMLP params: only mask-True entries) over batches, unbiased variance per entry, mean over entries. Restores the model's train/eval mode and leaves every `.grad` as None. Calls are counted in circuit_evals.
- `barren_plateau_probe(n_list, layers, ansatz="strong", encoder="angle_y", n_inits=200, seed=0, param_index=None, backend="torchsim") -> DataFrame[n, layers, var_grad, mean_grad]`: for each n, `n_inits` weight vectors ~ U(0, 2*pi) from `torch.Generator().manual_seed(seed * 1000 + n)`, data = zeros, gradient of the first readout output (<Z_0>) w.r.t. weight `param_index` (default: 1 for strong, i.e. theta of qubit 0 in layer 0; 0 otherwise), complex128; variance (ddof 1) and mean over inits. Batch the inits in one simulator call where possible.
- `bloch_lengths(qlayer, angles) -> (B, n)` norms of `qlayer.bloch_vectors(angles)`.
- `count_circuit_evals(model) -> int` sum of `circuit_evals` over QuantumLayers (0 if none).

### hqlab/pipeline.py
- `check_preregistration(cfg, repo=None, allow_dirty=False) -> (bool, str)`: `repo` default `runlog.repo_root()`. Seed >= 100 -> `(True, "dev seed")`. Else: `hypotheses/<experiment>.md` must exist (else reason containing `hypotheses/<experiment>.md` and "missing"), be tracked by git and have no uncommitted changes (else reason containing "commit"); unless `allow_dirty`, `git status --porcelain --untracked-files=no` restricted to `hqlab/`, `configs/`, `run.py` must be empty (else reason containing "uncommitted changes").
- `run_experiment(cfg, allow_dirty=False) -> dict`: prereg check (raise `PreregistrationError(reason)` on failure); `set_seed`; `create_run_dir`; `load_data`; `build_model`; `Trainer.fit`; `evaluate` on test; write `test_preds.npz` (idx, y_true, y_pred, probs); if quantum: `shot_sweep(... eval.shots_sweep, eval.repeats, seed=cfg seed, subset=eval.shots_subset)` -> `shots.json`; write `summary.json`; append the results row; return summary dict with at least `run_dir`, `run_id`, `test_acc`, `test_loss`, `n_test`, `val_acc_best`, `epochs_run`, `wall_clock_s`. `cfg["task"] == "rl"` -> `raise NotImplementedError("RL pipeline arrives in unit C")`.
- Results row: `params_quantum` = sum of QuantumLayer `n_params`; `params_slot` = trainable params in quantum slots (QuantumLayers or their twins); `params_classical` = count_trainable(model) - params_slot; `n_qubits`/`circuit_layers` from cfg qlayer; `backend` = cfg backend name; `shots`, `noise_model` (None in this unit unless backend.noise set: then a string like `depolarizing_p0.01`); `label_flip_rate_1k` = flip rate at N = 1000 if in the sweep; `grad_var_quantum_init` = `grad_var_init["quantum"]` if present; `config_path` = run_dir/config.yaml; `predictions_path` = run_dir/test_preds.npz; `created` ISO time.

### run.py
`python run.py CONFIG [--variant V] [--seed S] [--set K=V]... [--dry-run] [--all] [--allow-dirty]`
- Single run: `load_config` then `run_experiment`; on success print a short summary and, as the LAST stdout line, `run_dir: <path>`; exit 0.
- `--all`: for each variant in `cfg["variants"]` (insertion order; or just the default if none) and each seed in `cfg["seeds"]` (or `[cfg seed]`), resolve and run sequentially in-process; exit 0 only if all succeed.
- `PreregistrationError` -> reason on stderr, exit 2 (before any training). Other exceptions -> traceback on stderr, exit 1.

## Expected values
- E0 dressed counts: encoder 784*64+64+64*4+4 = 50500; quantum 4*4*3 = 48; head 4*10+10 = 50; params_classical = 50550; masked twin hidden 5 (49 full, 1 masked).
- `resolve_stages([{epochs 1, lr 1e-3, lr_quantum 1e-2}, {epochs 2, name joint}, {epochs 1, lr_scale 0.1}])` -> lrs (1e-3, 1e-2), (1e-3, 1e-2), (1e-4, 1e-3); names stage0, joint, stage2.

## Constraints
- Style: `AGENTS.md`. Shapes in docstrings. No prints in library code.
- Allowed libraries: torch, numpy, scipy, statsmodels, scikit-learn, pandas, pyarrow, pennylane, PyYAML, stdlib.
- Performance: one simulator call per minibatch; E0 full-MNIST epoch must stay under 1 minute on CPU (torchsim complex64, batch 64) - avoid per-sample Python loops.

## Harness check
```
.venv\Scripts\python -m pytest tests/test_m1_skeleton.py tests/test_m2_data.py tests/test_m3_torchsim.py -q -x
.venv\Scripts\python -c "from statsmodels.stats.contingency_tables import mcnemar; r=mcnemar([[50,12],[4,34]], exact=True); assert abs(r.pvalue-0.076812744140625)<1e-12"
.venv\Scripts\python -c "import pennylane as qml, numpy as np; t=qml.tape.QuantumScript(qml.StronglyEntanglingLayers(np.zeros((2,3,3)), wires=range(3)).decomposition()); print([o.name for o in t.operations][:7])"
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
