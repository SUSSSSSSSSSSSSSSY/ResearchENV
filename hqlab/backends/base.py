from abc import ABC, abstractmethod

import torch
from torch import Tensor

from hqlab.sim import measure
from hqlab.sim.circuit import Circuit, P


class Backend(ABC):
    """Execute a circuit on a whole batch of data with shared weights."""

    def __init__(self, dtype: torch.dtype | str) -> None:
        if isinstance(dtype, str):
            dtype = {"complex64": torch.complex64, "complex128": torch.complex128}.get(dtype)
        if dtype not in (torch.complex64, torch.complex128):
            raise ValueError("Backend dtype must be complex64 or complex128")
        self.dtype = dtype
        self.real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64

    @abstractmethod
    def state(self, circuit: Circuit, data: Tensor, weights: Tensor) -> Tensor:
        """Return the final complex statevectors (B, 2**n)."""

    @abstractmethod
    def execute(
        self, circuit: Circuit, data: Tensor, weights: Tensor,
        shots: int | None = None, generator: torch.Generator | None = None,
    ) -> Tensor:
        """Return exact or sampled real readouts (B, out_dim)."""

    def _sample_readout(
        self, circuit: Circuit, state: Tensor, shots: int,
        generator: torch.Generator | None,
    ) -> Tensor:
        if shots <= 0:
            raise ValueError("shots must be positive")
        n = circuit.n_qubits
        shaped = state.reshape(state.shape[0], *((2,) * n))
        bases = ("X", "Y", "Z") if circuit.readout == "bloch" else ("Z",)
        counts = [
            measure.sample_counts(measure.basis_probs(shaped, basis), shots, generator)
            for basis in bases
        ]
        if circuit.readout == "probs":
            output = counts[0].to(self.real_dtype) / shots
        else:
            expvals = [measure.expvals_from_counts(c, n, shots) for c in counts]
            output = torch.stack(expvals, dim=-1).flatten(1)
        return output.to(device=state.device, dtype=self.real_dtype)


def _parameters(params: tuple[P, ...], data: Tensor, weights: Tensor) -> list[Tensor]:
    values = []
    for ref in params:
        if ref.src == "data":
            values.append(data[:, ref.index])
        elif ref.src == "weight":
            values.append(weights[ref.index])
        else:
            values.append(data.new_tensor(ref.value))
    return values
