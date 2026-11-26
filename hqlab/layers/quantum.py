from math import tau

import torch
from torch import Tensor, nn

from hqlab.backends import get_backend
from hqlab.layers.ansatze import get_ansatz
from hqlab.layers.encoders import get_encoder
from hqlab.layers.twin import MaskedMLP
from hqlab.sim import measure
from hqlab.sim.circuit import Circuit


def build_circuit(
    n_qubits: int, layers: int, encoder: str, ansatz: str, readout: str,
    reupload: bool = False,
) -> Circuit:
    """Build the encoder, variational layers and readout for a register."""
    enc, ans = get_encoder(encoder), get_ansatz(ansatz)
    if layers < 0:
        raise ValueError("layers must be nonnegative")
    n_weights = ans.n_weights(n_qubits, layers)
    encoder_ops = enc.ops(n_qubits)
    ops = [] if reupload else list(encoder_ops)
    for layer in range(layers):
        if reupload:
            ops.extend(encoder_ops)
        ops.extend(ans.layer_ops(n_qubits, layer, ans.n_weights(n_qubits, layer)))
    return Circuit(n_qubits, ops, readout, enc.n_data(n_qubits), n_weights)


class QuantumLayer(nn.Module):
    """Batched quantum layer with (B, in_dim) inputs and (B, out_dim) readouts."""

    def __init__(
        self, n_qubits: int, layers: int, encoder: str, ansatz: str, readout: str,
        reupload: bool = False, backend: str = "torchsim", shots: int | None = None,
        init: str = "uniform", backend_options: dict | None = None,
        twin_mode: str = "masked", twin_activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.n_qubits, self.layers = n_qubits, layers
        self.encoder = get_encoder(encoder)
        self.circuit = build_circuit(n_qubits, layers, encoder, ansatz, readout, reupload)
        self.in_dim = self.encoder.in_dim(n_qubits)
        self.out_dim = self.circuit.out_dim
        self.n_params = self.circuit.n_weights
        self.weights = nn.Parameter(torch.empty(self.n_params, dtype=torch.float32))
        self.reset_parameters(init)
        self.backend = get_backend(backend, **(backend_options or {}))
        self.set_shots(shots)
        self.circuit_evals = 0
        self.classical_mode = False
        self.twin_mode, self.twin_activation = twin_mode, twin_activation
        self._encoder_bloch = Circuit(n_qubits, self.encoder.ops(n_qubits), "bloch")
        self._full_bloch = Circuit(
            n_qubits, self.circuit.ops, "bloch", self.circuit.n_data, self.n_params,
        )

    @torch.no_grad()
    def reset_parameters(self, init: str, generator: torch.Generator | None = None) -> None:
        """Initialize the (n_params,) weights using the supplied or global RNG."""
        weights = self.weights
        if generator is not None and generator.device != weights.device:
            weights = torch.empty_like(weights, device=generator.device)
        if init == "uniform":
            weights.uniform_(0, tau, generator=generator)
        elif init == "near_identity":
            weights.normal_(0, 0.01, generator=generator)
        else:
            raise ValueError(f"Unknown quantum initialization: {init!r}")
        if weights is not self.weights:
            self.weights.copy_(weights)

    def set_shots(self, shots: int | None, generator: torch.Generator | None = None) -> None:
        """Select exact or sampled readout and the sampling generator."""
        self.shots, self.shot_generator = shots, generator

    def twin(self, generator: torch.Generator | None = None) -> MaskedMLP:
        """Create a classical twin for the input, output and parameter counts."""
        return MaskedMLP(
            self.in_dim, self.out_dim, self.n_params, self.twin_mode, self.twin_activation, generator,
        )

    def set_classical_mode(self, flag: bool) -> None:
        """Use a temporary seeded twin in place of the circuit while enabled."""
        self.classical_mode = flag
        if not flag and hasattr(self, "stage_twin"):
            del self.stage_twin

    def _get_stage_twin(self) -> MaskedMLP:
        if not hasattr(self, "stage_twin"):
            self.stage_twin = self.twin(torch.Generator().manual_seed(0)).to(self.weights.device)
            self.stage_twin.train(self.training)
            self.stage_twin.requires_grad_(self.weights.requires_grad)
        return self.stage_twin

    def forward(self, angles: Tensor) -> Tensor:
        """Return float32 readouts (B, out_dim) for (B, in_dim) angles."""
        if self.classical_mode:
            return self._get_stage_twin()(angles).float()

        data = self.encoder.angles(angles)
        self.circuit_evals += angles.shape[0]
        if self.shots is None or not torch.is_grad_enabled():
            result = self.backend.execute(self.circuit, data, self.weights, self.shots, self.shot_generator)
        elif hasattr(self.backend, "density"):
            # Mixed-state backends (density) have no statevector: two calls, exact for the gradient,
            # sampled for the value (straight-through).
            exact = self.backend.execute(self.circuit, data, self.weights)
            with torch.no_grad():
                sampled = self.backend.execute(self.circuit, data, self.weights, self.shots, self.shot_generator)
            result = exact + (sampled - exact).detach()
        else:
            # Both readouts share one state evolution, including for backprop.
            state = self.backend.state(self.circuit, data, self.weights)
            with torch.no_grad():
                sampled = self.backend._sample_readout(self.circuit, state, self.shots, self.shot_generator)
            shaped = state.reshape(angles.shape[0], *((2,) * self.n_qubits))
            if self.circuit.readout == "probs":
                exact = measure.probs(shaped)
            elif self.circuit.readout == "bloch":
                exact = measure.bloch(shaped).flatten(1)
            else:
                exact = torch.stack([measure.expval_z(shaped, q) for q in range(self.n_qubits)], dim=1)
            result = exact + (sampled - exact).detach()
        return result.to(device=angles.device, dtype=torch.float32)

    def encoder_bloch_vectors(self, angles: Tensor) -> Tensor:
        """Return encoder-only Bloch vectors (B, n_qubits, 3)."""
        return self._bloch_vectors(self._encoder_bloch, angles, self.weights[:0])

    def bloch_vectors(self, angles: Tensor) -> Tensor:
        """Return full-circuit Bloch vectors (B, n_qubits, 3)."""
        return self._bloch_vectors(self._full_bloch, angles, self.weights)

    def _bloch_vectors(self, circuit: Circuit, angles: Tensor, weights: Tensor) -> Tensor:
        data = self.encoder.angles(angles)
        vectors = self.backend.execute(circuit, data, weights).to(angles.device)
        return vectors.reshape(angles.shape[0], self.n_qubits, 3)
