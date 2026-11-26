import torch
from torch import Tensor


def zero_state(
    batch: int, n_qubits: int, dtype: torch.dtype = torch.complex64,
    device: str | torch.device | None = None,
) -> Tensor:
    """Allocate (B, 2, ..., 2) states initialized to the all-zero basis."""
    state = torch.zeros((batch, 2 ** n_qubits), dtype=dtype, device=device)
    state[:, 0] = 1
    return state.view(batch, *((2,) * n_qubits))


def apply_1q(state: Tensor, U: Tensor, q: int) -> Tensor:
    """Apply (2, 2) or (B, 2, 2) gates to (B, 2, ..., 2) states."""
    if U.ndim == 2:
        U = U.expand(state.shape[0], -1, -1)
    moved = state.movedim(q + 1, -1)
    result = torch.einsum("b...j,bij->b...i", moved, U)
    return result.movedim(-1, q + 1)


def apply_2q(state: Tensor, U: Tensor, q0: int, q1: int) -> Tensor:
    """Apply (4, 4) or (B, 4, 4) gates with q0 as the first wire."""
    if U.ndim == 2:
        U = U.expand(state.shape[0], -1, -1)
    axes = (q0 + 1, q1 + 1)
    moved = state.movedim(axes, (-2, -1)).flatten(-2)
    result = torch.einsum("b...j,bij->b...i", moved, U)
    return result.unflatten(-1, (2, 2)).movedim((-2, -1), axes)


def apply_cnot(state: Tensor, control: int, target: int) -> Tensor:
    """Swap target amplitudes when the control bit is 1."""
    control_axis = control + 1
    target_axis = target + 1 - (target > control)
    unchanged = state.select(control_axis, 0)
    swapped = state.select(control_axis, 1).flip((target_axis,))
    return torch.stack((unchanged, swapped), dim=control_axis)


def apply_cz(state: Tensor, q0: int, q1: int) -> Tensor:
    """Flip the sign of the |11> slice on the selected wires."""
    index = [slice(None)] * state.ndim
    index[q0 + 1] = index[q1 + 1] = 1
    index = tuple(index)
    result = state.clone()
    result[index] = -state[index]
    return result
