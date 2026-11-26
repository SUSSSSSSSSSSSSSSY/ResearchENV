# Model zoo

Models are built by name from `hqlab.models.MODELS` (`model.name` in the config). Every model is built in its
quantum form first. With `model.quantum: false`, `build_model` replaces each `QuantumLayer` with its classical
twin (`QuantumLayer.twin()`), and nothing else changes.

| Name | Status | Used by |
|---|---|---|
| `dressed` | implemented | E0, E1 |
| `vector_dressed` | implemented | E1 |
| `actor_critic` | implemented (generic quantum critic) | E5, M9 |
| `patch_kernel` | stub | E2 |
| `patch_experts` | stub | E3 |
| `tree_measured` | stub | E4 |
| `tree_coherent` | stub | E4 |
| `tree_fractal` | stub | E4 |
| ansatz `qcnn_pool` | stub | E4 (coherent tree) |

A stub is registered so configs can name it, but building it raises `NotImplementedError` pointing here.
Write a stub's architecture in this file before implementing it and before writing its hypothesis card. Its
parameter counts are part of the hypothesis.

## dressed

```
x (B, 784)  ->  encoder: Linear(784, 64) - ReLU - Linear(64, in_dim)      # model.encoder_hidden: [64]
            ->  angle:   tanh(.) * pi/2                                   # model.angle_act
            ->  quantum: QuantumLayer(n_qubits, layers, encoder, ansatz, readout, reupload)
            ->  head:    Linear(out_dim, n_classes)  ->  logits
```

The module names `encoder`, `angle`, `quantum` and `head` are what `freeze:` lists in a stage refer to, and
what the per-module gradient-variance columns are named after (`grad_var_encoder`, ...).

E0 configuration (4 qubits, 4 strong layers, `angle_y`, ⟨Z⟩ readout) has these parameter counts:
encoder 50,500 · quantum slot 48 · head 50. Its twin is a masked MLP 4 → 5 → 4 with 49 weights, of which 1
is fixed at zero, so 48 are trainable.

## vector_dressed

The same structure, but it requires a 3-vector encoder (`euler3`, `axis_angle` or `bloch_state`). The
compressor then outputs 3 values per qubit. It is usually paired with the `bloch` readout (3 outputs per qubit).

## actor_critic

Defined for M9/E5. The actor is an MLP from observation to action logits (`rl.actor_hidden`). The critic has
the dressed structure, with observation scaling, `encoder`, `angle`, the `quantum` slot and a scalar `head`.
The actor is built before the critic, so both variants share an identical actor initialisation for a given
seed.

## Stubs to specify

For each stub below, record: input features (from `data.features`), the circuit(s) and qubit counts,
parameter counts per module, the classical twin(s) the hypothesis compares against, and the expected
circuits per image (section 8 of the original specification gives the performance targets).

- **patch_kernel (E2)**: row-encoded k×k patch kernel (for example 3×3 patches, 3 rows → 3 qubits through a
  3-vector encoder). Comparisons: conv twin with a matched parameter count, and an MLP twin. Data:
  `features: patches3s3` gives (N, 100, 9) and `meta["patch_positions"]`.
- **patch_experts (E3)**: per-patch experts plus an evaluator (MLP evaluator, 10-qubit evidence circuit) trained
  on held-out predictions (`Trainer.predict`).
- **tree_measured / tree_coherent / tree_fractal (E4)**: quadrant blocks of 4 qubits; measured tree = 4
  quadrant circuits plus a root (5 circuits per image); coherent tree = one 16-qubit circuit with `qcnn_pool`;
  fractal = shared weights across blocks.
