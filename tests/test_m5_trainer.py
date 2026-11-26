"""M5 - staged trainer: stages, freezing, per-group learning rates, early stopping, checkpoints.

Milestone test: a seeded run repeated twice gives identical metrics.
"""
import os

import pandas as pd
import pytest
import torch

from hqlab.config import load_config
from hqlab.data import load_data
from hqlab.layers import QuantumLayer
from hqlab.models import build_model
from hqlab.train import Trainer, resolve_stages, set_seed

E0 = "configs/experiments/E0_dressed.yaml"
TIMING = {"epoch_time_s", "wall_clock_s"}


@pytest.fixture(scope="module", autouse=True)
def _cwd(repo_root):
    old = os.getcwd()
    os.chdir(repo_root)
    yield
    os.chdir(old)


@pytest.fixture(scope="module")
def data():
    return load_data(load_config(E0, overrides=["data.subset=0.01"])["data"])


def make(data, tmp_path, *overrides, variant="quantum", seed=101):
    cfg = load_config(E0, variant=variant, seed=seed,
                      overrides=["data.subset=0.01", "train.stages=[{name: main, epochs: 1, lr: 0.001, lr_quantum: 0.01}]",
                                 f"logging.runs_dir={tmp_path.as_posix()}", *overrides])
    set_seed(cfg["seed"])
    model = build_model(cfg, data.feature_shape, data.n_classes)
    return cfg, model, Trainer(model, data, cfg, run_dir=tmp_path, device="cpu")


def test_resolve_stages_inherit_and_scale():
    st = resolve_stages([{"epochs": 1, "lr": 1e-3, "lr_quantum": 1e-2},
                         {"epochs": 2, "name": "joint"},
                         {"epochs": 1, "lr_scale": 0.1}])
    assert [(s["lr"], s["lr_quantum"]) for s in st] == [pytest.approx((1e-3, 1e-2)), pytest.approx((1e-3, 1e-2)),
                                                       pytest.approx((1e-4, 1e-3))]
    assert st[1]["name"] == "joint" and st[0]["name"] == "stage0" and st[2]["name"] == "stage2"
    assert all(s["quantum"] is True and s["freeze"] == [] and s["init_quantum"] is None for s in st)
    st2 = resolve_stages([{"epochs": 1, "lr": 0.005}])
    assert st2[0]["lr_quantum"] == pytest.approx(0.005)


def test_optimizer_param_groups(data, tmp_path):
    cfg, model, tr = make(data, tmp_path)
    opt = tr.make_optimizer(resolve_stages(cfg["train"]["stages"])[0])
    groups = {g["name"]: g for g in opt.param_groups}
    assert groups["classical"]["lr"] == pytest.approx(1e-3)
    assert groups["quantum"]["lr"] == pytest.approx(1e-2)
    assert any(p is model.quantum.weights for p in groups["quantum"]["params"])
    # the twin occupies the quantum slot and gets lr_quantum when train.twin_lr == "quantum" (default)
    cfg_t, model_t, tr_t = make(data, tmp_path, variant="twin")
    gt = {g["name"]: g for g in tr_t.make_optimizer(resolve_stages(cfg_t["train"]["stages"])[0]).param_groups}
    slot = {id(p) for p in model_t.quantum.parameters()}
    assert {id(p) for p in gt["quantum"]["params"]} == slot
    cfg_c, model_c, tr_c = make(data, tmp_path, "train.twin_lr=classical", variant="twin")
    gc = {g["name"]: g for g in tr_c.make_optimizer(resolve_stages(cfg_c["train"]["stages"])[0]).param_groups}
    assert "quantum" not in gc or len(gc["quantum"]["params"]) == 0


def test_seeded_run_repeated_twice_identical(data, tmp_path):
    hist = []
    for k in range(2):
        d = tmp_path / f"r{k}"
        d.mkdir()
        cfg, model, tr = make(data, d, "train.stages=[{epochs: 2, lr: 0.001, lr_quantum: 0.01}]")
        res = tr.fit()
        m = pd.read_csv(d / "metrics.csv")
        hist.append((res, m, model))
    (r0, m0, a), (r1, m1, b) = hist
    assert len(m0) == 2 and r0["epochs_run"] == 2
    cols = [c for c in m0.columns if c not in TIMING]
    pd.testing.assert_frame_equal(m0[cols], m1[cols])
    for (k, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(x, y), k


def test_metrics_columns(data, tmp_path):
    cfg, model, tr = make(data, tmp_path)
    res = tr.fit()
    m = pd.read_csv(tmp_path / "metrics.csv")
    for c in ("stage", "stage_epoch", "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr",
              "lr_quantum", "epoch_time_s", "circuit_evals", "grad_var_encoder", "grad_var_quantum", "grad_var_head"):
        assert c in m.columns, c
    n_train = len(data.train)
    # circuit evaluations per epoch: one per training image, plus validation images, plus grad-var batches
    assert m["circuit_evals"].iloc[0] >= n_train
    assert set(res) >= {"history", "epochs_run", "best_val_loss", "val_acc_best", "wall_clock_s",
                        "circuit_evals", "grad_var_init"}
    assert res["grad_var_init"]["quantum"] > 0


def test_twin_run_has_no_circuit_evals(data, tmp_path):
    cfg, model, tr = make(data, tmp_path, variant="twin")
    res = tr.fit()
    assert res["circuit_evals"] == 0


def test_freeze_and_stage_checkpoints(data, tmp_path):
    cfg, model, tr = make(data, tmp_path,
                          "train.stages=[{name: a, epochs: 1, lr: 0.01}, {name: b, epochs: 1, freeze: [encoder]}]")
    enc0 = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    head0 = model.head.weight.clone()
    # capture encoder after stage a via the stage checkpoint
    tr.fit()
    ck_a = torch.load(tmp_path / "checkpoints" / "stage0_a.pt", weights_only=False)
    ck_b = torch.load(tmp_path / "checkpoints" / "stage1_b.pt", weights_only=False)
    enc_a = {k[len("encoder."):]: v for k, v in ck_a["model"].items() if k.startswith("encoder.")}
    enc_b = {k[len("encoder."):]: v for k, v in ck_b["model"].items() if k.startswith("encoder.")}
    assert any(not torch.equal(enc0[k], enc_a[k]) for k in enc0)          # trained in stage a
    assert all(torch.equal(enc_a[k], enc_b[k]) for k in enc_a)            # frozen in stage b
    assert not torch.equal(ck_a["model"]["head.weight"], ck_b["model"]["head.weight"])
    assert (tmp_path / "checkpoints" / "best.pt").is_file()
    assert all(p.requires_grad for p in model.encoder.parameters())       # unfrozen afterwards


def test_classical_pretrain_stage_and_near_identity_init(data, tmp_path):
    cfg, model, tr = make(data, tmp_path, "train.restore_best=false",
                          "train.stages=[{name: pre, epochs: 1, lr: 0.01, quantum: false}, "
                          "{name: joint, epochs: 1, init_quantum: near_identity}]")
    w0 = model.quantum.weights.detach().clone()
    seen = {}

    def hook(stage_index, stage, model_):
        seen[stage_index] = (model_.quantum.weights.detach().clone(), model_.quantum.circuit_evals)

    tr.on_stage_start = hook
    tr.fit()
    w_pre_start, evals_pre_start = seen[0]
    w_pre_end, evals_pre_end = seen[1]
    # stage "pre" (quantum: false): quantum weights untouched and no circuit evaluated during the stage
    assert torch.equal(w_pre_start, w0) and torch.equal(w_pre_end, w0)
    assert evals_pre_end == evals_pre_start
    # near_identity re-initialisation happened at the start of stage 1, then training moved the weights a bit
    assert float(model.quantum.weights.abs().max()) < 1.0
    assert model.quantum.circuit_evals > 0


def test_early_stopping(data, tmp_path):
    cfg, model, tr = make(data, tmp_path, "train.early_stopping.patience=1",
                          "train.stages=[{epochs: 5, lr: 0.0, lr_quantum: 0.0}]")
    res = tr.fit()
    assert res["epochs_run"] == 2   # epoch 1 sets the best, epoch 2 does not improve strictly -> stop


def test_predict_and_aux_loss(data, tmp_path):
    cfg, model, tr = make(data, tmp_path)
    logits = tr.predict("val")
    assert logits.shape == (len(data.val), data.n_classes)

    class Aux(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            out = self.inner(x)
            return {"logits": out, "aux_loss": out.pow(2).mean() * 0.0 + 1.0}

    tr2 = Trainer(Aux(model), data, cfg, run_dir=None, device="cpu")
    r = tr2.fit()
    assert r["history"][0]["train_loss"] > 1.0   # aux loss of 1.0 added to the cross-entropy
