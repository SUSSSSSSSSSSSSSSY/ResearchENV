import torch
from torch import Tensor

from hqlab.backends.base import Backend, _parameters
from hqlab.backends.torchsim import _ROTATIONS
from hqlab.sim import gates, measure, noise
from hqlab.sim.circuit import Circuit


class DensityMatrixBackend(Backend):
    """Batched PyTorch density matrices with gate and measurement noise."""

    def __init__(
        self, dtype: torch.dtype | str = torch.complex64,
        device: str | torch.device = "cpu", depolarizing: float = 0.0, readout: float = 0.0,
    ) -> None:
        super().__init__(dtype)
        if not 0 <= depolarizing <= 1 or not 0 <= readout <= 1:
            raise ValueError("Noise probabilities must be between zero and one")
        self.device = torch.device(device)
        self.depolarizing, self.readout = depolarizing, readout
        self._constants = {
            name: gates.matrix(name, self.dtype).to(self.device)
            for name in ("H", "X", "Y", "Z", "CNOT", "CZ", "Sdg")
        }

    def density(self, circuit: Circuit, data: Tensor, weights: Tensor) -> Tensor:
        """Return the pre-measurement density matrices (B, 2**n, 2**n)."""
        data = data.to(device=self.device, dtype=self.real_dtype)
        weights = weights.to(device=self.device, dtype=self.real_dtype)
        batch, n = data.shape[0], circuit.n_qubits
        size = 2 ** n
        rho = torch.zeros((batch, size, size), dtype=self.dtype, device=self.device)
        rho[:, 0, 0] = 1
        rho = rho.reshape(batch, *((2,) * (2 * n)))
        for op in circuit.ops:
            if op.params:
                params = _parameters(op.params, data, weights)
                if op.name == "AxisAngle":
                    unitary = gates.axis_angle(torch.stack(torch.broadcast_tensors(*params), dim=-1))
                else:
                    unitary = _ROTATIONS[op.name](*params)
            else:
                unitary = self._constants[op.name]
            rho = noise.apply_unitary(rho, unitary, op.wires)
            if self.depolarizing:
                for wire in op.wires:
                    rho = noise.depolarize(rho, wire, self.depolarizing)
        return rho.reshape(batch, size, size)

    def state(self, circuit: Circuit, data: Tensor, weights: Tensor) -> Tensor:
        """Raise because a mixed state has no statevector representation."""
        raise NotImplementedError("DensityMatrixBackend returns density matrices via density()")

    def _basis_probs(self, rho: Tensor, n: int, basis: str) -> Tensor:
        if basis != "Z":
            batch, size, _ = rho.shape
            rho = rho.reshape(batch, *((2,) * (2 * n)))
            for name in measure._BASIS_ROTATIONS[basis]:
                for wire in range(n):
                    rho = noise.apply_unitary(rho, self._constants[name], (wire,))
            rho = rho.reshape(batch, size, size)
        return noise.confuse_readout(rho.diagonal(dim1=-2, dim2=-1).real, n, self.readout)

    def _exact(self, circuit: Circuit, rho: Tensor) -> Tensor:
        n = circuit.n_qubits
        if circuit.readout == "probs":
            return self._basis_probs(rho, n, "Z")
        indices = torch.arange(2 ** n, device=rho.device)
        diagonal = rho.diagonal(dim1=-2, dim2=-1).real
        expectations = []
        for wire in range(n):
            bit = 1 << (n - wire - 1)
            zero = indices[indices.bitwise_and(bit) == 0]
            one = zero + bit
            z = (diagonal[:, zero] - diagonal[:, one]).sum(dim=1)
            if circuit.readout == "bloch":
                coherence = rho[:, zero, one].sum(dim=1)
                expectations.extend((2 * coherence.real, -2 * coherence.imag))
            expectations.append(z)
        return (1 - 2 * self.readout) * torch.stack(expectations, dim=1)

    def execute(
        self, circuit: Circuit, data: Tensor, weights: Tensor,
        shots: int | None = None, generator: torch.Generator | None = None,
    ) -> Tensor:
        """Return exact or sampled noisy readouts (B, out_dim)."""
        if shots is None:
            return self._exact(circuit, self.density(circuit, data, weights))
        if shots <= 0:
            raise ValueError("shots must be positive")
        with torch.no_grad():
            rho = self.density(circuit, data, weights)
            n = circuit.n_qubits
            bases = ("X", "Y", "Z") if circuit.readout == "bloch" else ("Z",)
            counts = [measure.sample_counts(self._basis_probs(rho, n, basis), shots, generator) for basis in bases]
            if circuit.readout == "probs":
                output = counts[0].to(self.real_dtype) / shots
            else:
                output = torch.stack([measure.expvals_from_counts(c, n, shots) for c in counts], dim=-1).flatten(1)
            return output.to(device=self.device, dtype=self.real_dtype)
