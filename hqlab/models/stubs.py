from hqlab.models import ModelFactory, register_model


def _stub(name: str, experiment: str) -> ModelFactory:
    def build(cfg: dict, feature_shape: tuple[int, ...], n_classes: int):
        raise NotImplementedError(
            f"model '{name}' is a stub: its architecture is specified in docs/MODELS.md before {experiment}"
        )
    return build


for name, experiment in {
    "patch_kernel": "E2",
    "patch_experts": "E3",
    "tree_measured": "E4",
    "tree_coherent": "E4",
    "tree_fractal": "E4",
}.items():
    register_model(name)(_stub(name, experiment))
