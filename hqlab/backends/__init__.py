from hqlab.backends.base import Backend

__all__ = ["get_backend", "Backend"]


def get_backend(name: str, **options: object) -> Backend:
    """Create the named backend with the supplied options."""
    if name == "torchsim":
        from hqlab.backends.torchsim import TorchSimBackend

        return TorchSimBackend(**options)
    if name == "pennylane":
        from hqlab.backends.pennylane_backend import PennyLaneBackend

        return PennyLaneBackend(**options)
    raise ValueError(f"Unknown backend: {name!r}")
