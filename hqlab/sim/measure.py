from collections.abc import Sequence

import torch
from torch import Tensor

from hqlab.sim import gates
from hqlab.sim.state import apply_1q

_BASIS_ROTATIONS = {"X": ("H",), "Y": ("Sdg", "H"), "Z": ()}


def probs(state: Tensor, wires: Sequence[int] | None = None) -> Tensor:
    """Return (B, 2**k) probabilities in the supplied wire order."""
    squared = state.real.square() + state.imag.square()
    batch = state.shape[0]
    all_wires = range(state.ndim - 1)
    if wires is None:
        return squared.reshape(batch, 2 ** len(all_wires))
    measured = list(wires)
    remaining = [q for q in all_wires if q not in measured]
    ordered = squared.permute(0, *(q + 1 for q in measured + remaining))
    marginal = ordered.reshape(batch, 2 ** len(measured), 2 ** len(remaining))
    return marginal.sum(dim=-1)


def expval_z(state: Tensor, q: int) -> Tensor:
    """Return the (B,) Z expectation on wire q."""
    p0, p1 = probs(state, [q]).unbind(-1)
    return p0 - p1


def _rotate_basis(state: Tensor, basis: str, wires: Sequence[int]) -> Tensor:
    if basis not in _BASIS_ROTATIONS:
        raise ValueError(f"Unknown measurement basis: {basis!r}")
    for gate in _BASIS_ROTATIONS[basis]:
        unitary = gates.matrix(gate, dtype=state.dtype).to(state.device)
        for wire in wires:
            state = apply_1q(state, unitary, wire)
    return state


def expval_x(state: Tensor, q: int) -> Tensor:
    """Return the (B,) X expectation on wire q."""
    return expval_z(_rotate_basis(state, "X", [q]), q)


def expval_y(state: Tensor, q: int) -> Tensor:
    """Return the (B,) Y expectation on wire q."""
    return expval_z(_rotate_basis(state, "Y", [q]), q)


def bloch(state: Tensor) -> Tensor:
    """Return per-wire X, Y and Z expectations with shape (B, n, 3)."""
    return torch.stack([
        torch.stack((expval_x(state, q), expval_y(state, q), expval_z(state, q)), dim=-1)
        for q in range(state.ndim - 1)
    ], dim=1)


def basis_probs(state: Tensor, basis: str) -> Tensor:
    """Return (B, 2**n) full-register probabilities in basis X, Y or Z."""
    return probs(_rotate_basis(state, basis, range(state.ndim - 1)))


def sample_counts(
    probs: Tensor, shots: int, generator: torch.Generator | None = None,
) -> Tensor:
    """Sample (B, K) CPU counts via conditional binomials.

    If generator is None, use PyTorch's default CPU generator.
    """
    probabilities = probs.detach().to(device="cpu", dtype=torch.float64)
    batch, bins = probabilities.shape
    remaining = torch.full((batch,), shots, dtype=torch.float64, device=probabilities.device)
    cumulative = torch.zeros_like(remaining)
    counts = []
    for p in probabilities.unbind(dim=1)[:-1]:
        conditional = (p / (1 - cumulative).clamp_min(1e-30)).clamp(0, 1)
        drawn = torch.binomial(remaining, conditional, generator=generator)
        counts.append(drawn)
        remaining = remaining - drawn
        cumulative = cumulative + p
    counts.append(remaining)
    return torch.stack(counts, dim=1).to(torch.int64)


def expvals_from_counts(counts: Tensor, n: int, shots: int) -> Tensor:
    """Convert (B, 2**n) joint counts into (B, n) expectations."""
    batch = counts.shape[0]
    expectations = []
    for wire in range(n):
        by_bit = counts.reshape(batch, 2 ** wire, 2, 2 ** (n - wire - 1))
        zero, one = by_bit.sum(dim=(1, 3)).unbind(-1)
        expectations.append(zero - one)
    return torch.stack(expectations, dim=1).to(torch.float64) / shots
