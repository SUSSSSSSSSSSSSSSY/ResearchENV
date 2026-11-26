from torch import Tensor

from hqlab.layers import QuantumLayer


def bloch_lengths(qlayer: QuantumLayer, angles: Tensor) -> Tensor:
    """Return Bloch-vector lengths (B, n_qubits) for (B, in_dim) angles."""
    return qlayer.bloch_vectors(angles).norm(dim=-1)
