# hqlab design notes

This file records how the implementation maps onto the specification "Research Environment for Hybrid vs
Classical Neural Networks" (26 Nov 2026), and every place where it makes a choice the specification left
open or deliberately differs from it. Read it before changing anything that affects comparability of runs.

## Guarantees and where they are enforced

| Guarantee | Mechanism | Test |
|---|---|---|
| 1 Reproducible | resolved `config.yaml` + `env.json` (git hash, dirty flag, package versions) in every run folder; fixed split seed; `set_seed` + deterministic algorithms; data order from a seeded generator; final runs refuse a dirty code tree | `test_m2_data`, `test_m5_trainer::test_seeded_run_repeated_twice_identical`, `test_pipeline::test_rerun_same_seed_reproduces` |
| 2 Matched baseline | `QuantumLayer.twin()` = masked MLP with exactly the circuit's trainable parameter count; `model.quantum: false` swaps every QuantumLayer and nothing else | `test_m4_layers` |
| 3 Statistically tested | `hqlab.stats`: McNemar (exact below 25 discordant pairs), Holm, bootstrap CIs, Welch, Mann-Whitney; `compare_variants`, `compare_returns` | `test_m6_eval_stats` |
| 4 Simulator-verified | torchsim vs PennyLane on 1,000 random circuits (1-8 qubits, 1e-6); gradients vs finite differences (1e-4) and vs PennyLane backprop | `test_m3_torchsim` |
| 5 Diagnosed | per-module gradient variance at init and every epoch, circuit evaluations and seconds per epoch in `metrics.csv`; shot sweep + label-flip rate; barren-plateau probe; Bloch lengths | `test_m7_diagnostics` |
| 6 Pre-registered and kept | `run.py` refuses seeds < 100 unless `hypotheses/<experiment>.md` is committed and unchanged; every run, positive or not, appends one row to `results/results.parquet` | `test_pipeline` |

## Decisions that differ from or extend the specification

1. **Twin parameter matching is exact, by masking.** The specification asks for an MLP "with a hidden width
   chosen so its parameter count is the closest possible", and the M4 test asks for 10% agreement. A
   one-hidden-layer MLP grows in steps of (in + out + 1) parameters per hidden unit. For most small circuits
   it cannot get within 10%: over n = 1-10 qubits, 1-6 layers and all encoder, ansatz and readout combinations,
   1,117 of 1,440 configurations miss. Example: a 3-qubit, 2-layer strong circuit with `euler3` has 18
   parameters, and the nearest MLPs have 16 or 30. The twin therefore takes the smallest MLP with at least as
   many parameters and fixes the surplus weights at zero with a constant mask, chosen by a fixed seed, so
   trainable parameters equal the circuit's exactly. `model.twin.mode: closest` restores the plain rule.
   Parameter counts everywhere (`count_trainable`, results columns) count trainable entries only.
2. **Twin initialisation is independent of the model seed stream.** `build_model` always builds the quantum
   model first and initialises each twin from its own generator (`seed * 7919 + k`). The encoder and head
   therefore get identical initial weights in both variants for the same seed (run rule 4).
3. **Twin learning rate.** The twin sits in the quantum slot and by default uses `lr_quantum`
   (`train.twin_lr: quantum`), so the only difference between variants is the module. Use
   `train.twin_lr: classical` if the twin's tuning grid should treat it as a classical layer; run rule 2
   (equal tuning effort) still applies.
4. **`dense64` is a model component.** The specification's `features: dense64` means the learned compressor
   784 → Dense 64 (ReLU) → Dense n_qubits. It is configured as `model.encoder_hidden: [64]`, and the data
   features are `flat784`.
5. **Angles.** The compressor output is mapped to rotation angles by `tanh(x)·π/2` (`model.angle_act`).
6. **Encoders.** `angle_y`: RY(x_i). `euler3`: RX, RY, RZ by the three components. `axis_angle`: a rotation
   by |v| about the axis v/|v|. `bloch_state`: prepares the qubit whose Bloch vector points along v
   (θ = atan2(√(x²+y²), z), φ = atan2(y, x)), so its length is discarded.
7. **`strong` ansatz** is gate-for-gate identical to PennyLane's `StronglyEntanglingLayers` (default CNOT
   ranges), which the M4 test checks.
8. **Shots.** Finite-shot readouts are sampled jointly per measurement basis from the exact probabilities
   (`bloch` uses three basis settings: X, Y, Z). In a forward pass with gradients enabled, the value is the
   sampled one and the gradient is that of the exact expectation (straight-through). This makes finite-shot
   training possible, e.g. the E5 `quantum_shots` critic. Hardware gradients would also carry shot noise,
   which this does not model.
9. **Subset** is stratified and applied to train, validation and test alike. Final runs use `subset: 1.0`.
10. **Predictions** are stored as `test_preds.npz` (`idx`, `y_true`, `y_pred`, `probs`) instead of `.npy`, so
    paired tests can check that two runs saw the same images.
11. **Pre-registration gate.** Final seeds (< 100) require the hypothesis card to be committed and unchanged,
    and the tracked code under `hqlab/`, `configs/` and `run.py` to be clean. `--allow-dirty` overrides the
    code check (the dirty flag is recorded in `env.json`); nothing overrides the card check.
12. **Noise model** (density backend). After every gate, each wire it acts on goes through a single-qubit
    depolarizing channel with probability p. Readout flips each measured bit with probability q, which
    scales single-qubit expectations by (1 − 2q). The backend is verified against PennyLane `default.mixed`.
13. **Best-epoch restore** (`train.restore_best`) only considers epochs from stages with `quantum` enabled.
    The stage config decides, so quantum and twin variants follow the same rule. Otherwise a
    classical-pretraining stage could win and be restored onto an untrained circuit.
14. **Noisy finite-shot training.** On the density backend, a forward pass with shots runs the backend twice:
    exact for the gradient and sampled for the value (straight-through, as in item 8).
15. **E2-E5 architectures are stubs** (see `docs/MODELS.md`), except the generic `actor_critic` needed by M9.

## Escalation ladder (from the specification)

A quantum claim moves up one rung at a time, and the thesis states which rung it reached:
1. beats its twin on a simulator (exact expectations);
2. still beats it with N = 1000 shots and with a depolarizing noise model (`backend.name: density`);
3. still beats it after a classical surrogate (Fourier or random-features model fitted to the circuit) is
   tried (not built yet);
4. survives on real hardware (`hqlab.backends.qiskit_backend.IBMRunner`);
5. holds at a qubit count beyond comfortable classical simulation.

## Conventions

- Wire 0 is the most significant bit of a basis-state index (PennyLane convention). Qiskit export maps wire i
  to Qiskit qubit i and bit-reverses Qiskit's little-endian indices when reading results.
- Seeds 0-4 (0-9 for RL) are reserved for final runs; development uses 100+.
- Notebooks read `results/`; they never train.
