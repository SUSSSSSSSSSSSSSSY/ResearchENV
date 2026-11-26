import torch
from torch import Tensor

from hqlab.backends.base import Backend, _parameters
from hqlab.sim import gates, measure, state
from hqlab.sim.circuit import Circuit

_ROTATIONS = {"RX": gates.rx, "RY": gates.ry, "RZ": gates.rz, "Rot": gates.rot}


class TorchSimBackend(Backend):
    """Batched PyTorch statevector backend."""

    def __init__(
        self, dtype: torch.dtype | str = torch.complex64,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(dtype)
        self.device = torch.device(device)
        self._constants = {
            name: gates.matrix(name, self.dtype).to(self.device) for name in ("H", "X", "Y", "Z")
        }

    def _state_tensor(self, circuit: Circuit, data: Tensor, weights: Tensor) -> Tensor:
        data = data.to(device=self.device, dtype=self.real_dtype)
        weights = weights.to(device=self.device, dtype=self.real_dtype)
        result = state.zero_state(data.shape[0], circuit.n_qubits, self.dtype, self.device)
        for op in circuit.ops:
            if op.name == "CNOT":
                result = state.apply_cnot(result, *op.wires)
                continue
            if op.name == "CZ":
                result = state.apply_cz(result, *op.wires)
                continue
            if op.params:
                params = _parameters(op.params, data, weights)
                if op.name == "AxisAngle":
                    unitary = gates.axis_angle(torch.stack(torch.broadcast_tensors(*params), dim=-1))
                else:
                    unitary = _ROTATIONS[op.name](*params)
            else:
                unitary = self._constants[op.name]
            result = state.apply_1q(result, unitary, op.wires[0])
        return result

    def state(self, circuit: Circuit, data: Tensor, weights: Tensor) -> Tensor:
        """Return the final complex statevectors (B, 2**n)."""
        return self._state_tensor(circuit, data, weights).flatten(1)

    def execute(
        self, circuit: Circuit, data: Tensor, weights: Tensor,
        shots: int | None = None, generator: torch.Generator | None = None,
    ) -> Tensor:
        """Return exact or sampled real readouts (B, out_dim)."""
        if shots is not None:
            with torch.no_grad():
                return self._sample_readout(circuit, self.state(circuit, data, weights), shots, generator)

        result = self._state_tensor(circuit, data, weights)
        if circuit.readout == "probs":
            return measure.probs(result)
        if circuit.readout == "bloch":
            return measure.bloch(result).flatten(1)
        return torch.stack([measure.expval_z(result, q) for q in range(circuit.n_qubits)], dim=1)
