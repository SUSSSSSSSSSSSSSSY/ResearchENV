import torch
from torch import Tensor

from hqlab.sim import state


def noise_model_name(noise: dict | None) -> str | None:
    """Format nonzero channel probabilities for experiment records."""
    if not noise:
        return None
    parts = [f"{name}_p{noise[name]:g}" for name in ("depolarizing", "readout") if noise.get(name)]
    return "_".join(parts) or None


def apply_unitary(rho: Tensor, unitary: Tensor, wires: tuple[int, ...]) -> Tensor:
    """Conjugate (B, 2, ..., 2) density tensors with a local gate."""
    n = (rho.ndim - 1) // 2
    if len(wires) == 1:
        wire, = wires
        rho = state.apply_1q(rho, unitary, wire)
        return state.apply_1q(rho, unitary.conj(), n + wire)
    first, second = wires
    rho = state.apply_2q(rho, unitary, first, second)
    return state.apply_2q(rho, unitary.conj(), n + first, n + second)


def depolarize(rho: Tensor, wire: int, p: float) -> Tensor:
    """Apply a single-wire depolarizing channel to (B, 2, ..., 2) states."""
    n = (rho.ndim - 1) // 2
    axes = (wire + 1, n + wire + 1)
    blocks = rho.movedim(axes, (-2, -1))
    # The Pauli mixture scales the original block and adds its trace to the diagonal.
    shrink = 1 - 4 * p / 3
    traced = (2 * p / 3) * (blocks[..., 0, 0] + blocks[..., 1, 1])
    identity = torch.eye(2, dtype=rho.dtype, device=rho.device)
    result = shrink * blocks + traced[..., None, None] * identity
    return result.movedim((-2, -1), axes)


def confuse_readout(probs: Tensor, n: int, q: float) -> Tensor:
    """Apply independent bit flips to (B, 2**n) basis probabilities."""
    if q == 0:
        return probs
    shaped = probs.unflatten(1, (2,) * n)
    for wire in range(n):
        shaped = (1 - q) * shaped + q * shaped.flip((wire + 1,))
    return shaped.flatten(1)
