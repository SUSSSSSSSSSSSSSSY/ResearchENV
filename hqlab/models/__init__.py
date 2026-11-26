from collections.abc import Callable

import torch
from torch import nn

from hqlab.layers import QuantumLayer

ModelFactory = Callable[[dict, tuple[int, ...], int], nn.Module]
MODELS: dict[str, ModelFactory] = {}


def register_model(name: str) -> Callable[[ModelFactory], ModelFactory]:
    """Register a model factory under the given configuration name."""
    def register(factory: ModelFactory) -> ModelFactory:
        MODELS[name] = factory
        return factory
    return register


def quantum_layers(model: nn.Module) -> list[tuple[str, QuantumLayer]]:
    """List the names and instances of quantum layers in traversal order."""
    return [(name, mod) for name, mod in model.named_modules() if isinstance(mod, QuantumLayer)]


def build_model(cfg: dict, feature_shape: tuple[int, ...], n_classes: int) -> nn.Module:
    """Build a seeded quantum model or its matched twin variant."""
    torch.manual_seed(cfg["seed"])
    model = MODELS[cfg["model"]["name"]](cfg, feature_shape, n_classes)
    if not cfg["model"]["quantum"]:
        for k, (name, layer) in enumerate(quantum_layers(model)):
            generator = torch.Generator().manual_seed(cfg["seed"] * 7919 + k)
            twin = layer.twin(generator=generator)
            if not name:
                return twin
            parent, _, attr = name.rpartition(".")
            setattr(model.get_submodule(parent), attr, twin)
    return model


from hqlab.models import dressed, stubs

__all__ = ["MODELS", "register_model", "build_model", "quantum_layers"]
