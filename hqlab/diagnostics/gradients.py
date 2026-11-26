from collections.abc import Callable, Iterable, Sequence
from math import tau

import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hqlab.backends import get_backend
from hqlab.layers import build_circuit
from hqlab.layers.encoders import get_encoder
from hqlab.layers.twin import MaskedMLP
from hqlab.models import quantum_layers
from hqlab.sim.circuit import Circuit, D, Op


def grad_variance(
    model: nn.Module, batches: Iterable[tuple[Tensor, Tensor]],
    loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
) -> dict[str, float]:
    """Average the per-parameter gradient variance over minibatches per child."""
    if loss_fn is None:
        loss_fn = F.cross_entropy
    masks = {
        id(twin.get_parameter(name)): mask
        for twin in model.modules() if isinstance(twin, MaskedMLP)
        for name, mask in twin.masks().items()
    }
    groups = {
        name: [p for p in child.parameters() if p.requires_grad]
        for name, child in model.named_children()
    }
    groups = {name: params for name, params in groups.items() if params}
    params = tuple(dict.fromkeys(p for group in groups.values() for p in group))
    rows: dict[str, list[Tensor]] = {name: [] for name in groups}
    model.zero_grad(set_to_none=True)
    if not params:
        return {}

    with torch.enable_grad():
        for x, y in batches:
            out = model(x)
            logits = out["logits"] if isinstance(out, dict) else out
            loss = loss_fn(logits, y)
            gradients = torch.autograd.grad(loss, params, allow_unused=True) if loss.requires_grad else (None,) * len(params)
            by_param = dict(zip(params, gradients))
            for name, group in groups.items():
                values = []
                for param in group:
                    grad = by_param[param]
                    if grad is None:
                        grad = torch.zeros_like(param)
                    mask = masks.get(id(param))
                    values.append(grad.flatten() if mask is None else grad[mask])
                rows[name].append(torch.cat(values).detach())
    return {
        name: float(torch.stack(values).var(dim=0, correction=1).mean())
        if len(values) > 1 and values[0].numel() else float("nan")
        for name, values in rows.items()
    }


def barren_plateau_probe(
    n_list: Sequence[int], layers: int, ansatz: str = "strong", encoder: str = "angle_y",
    n_inits: int = 200, seed: int = 0, param_index: int | None = None, backend: str = "torchsim",
) -> pd.DataFrame:
    """Summarize first-readout gradients over batched random initializations."""
    simulator = get_backend(backend, dtype="complex128")
    enc = get_encoder(encoder)
    index = (1 if ansatz == "strong" else 0) if param_index is None else param_index
    rows = []
    for n in n_list:
        circuit = build_circuit(n, layers, encoder, ansatz, "z")
        # Make weight references batched data columns so each state sees its
        # own initialization. Each output depends on only its corresponding row.
        ops = [
            Op(op.name, op.wires, tuple(
                D(circuit.n_data + ref.index) if ref.src == "weight" else ref for ref in op.params
            ))
            for op in circuit.ops
        ]
        batched = Circuit(n, ops, "z", circuit.n_data + circuit.n_weights)
        generator = torch.Generator().manual_seed(seed * 1000 + n)
        with torch.enable_grad():
            weights = torch.rand((n_inits, circuit.n_weights), generator=generator, dtype=torch.float64)
            weights = (weights * tau).requires_grad_()
            data = enc.angles(weights.new_zeros((n_inits, enc.in_dim(n))))
            readout = simulator.execute(batched, torch.cat((data, weights), dim=1), weights.new_empty(0))
            gradient, = torch.autograd.grad(readout[:, 0].sum(), weights)
        selected = gradient[:, index]
        rows.append((n, layers, float(selected.var(correction=1)), float(selected.mean())))
    return pd.DataFrame(rows, columns=["n", "layers", "var_grad", "mean_grad"])


def count_circuit_evals(model: nn.Module) -> int:
    """Sum per-image forward counters over the model's quantum layers."""
    return sum(layer.circuit_evals for _, layer in quantum_layers(model))
