"""A tiny training run on CPU: files written, resuming, scoring, refused settings."""

import json

import numpy as np
import pytest
import torch
import yaml

from deepvoid.io import save_volume
from deepvoid.volume import Volume

from deepvoid_torch.train import check_ported, evaluate_run, run


def _toy(tmp_path, **training):
    n, box = 32, 64.0
    rng = np.random.default_rng(2)
    labels = rng.choice(4, size=(n, n, n), p=[0.5, 0.25, 0.2, 0.05]).astype(np.uint8)
    save_volume(Volume(labels, box, {}), tmp_path / "m.npz")
    for name, spacing in (("d3", 3.0), ("d5", 5.0)):
        save_volume(Volume(rng.poisson(1.0, (n, n, n)).astype(np.float32), box, {"spacing": spacing}),
                    tmp_path / f"{name}.npz", dtype="float32")
    spec = {"simulations": {"toy": {"box_size": box}},
            "datasets": {"m": {"file": "m.npz", "sim": "toy", "field": "mask"},
                         "d3": {"file": "d3.npz", "sim": "toy", "spacing": 3.0},
                         "d5": {"file": "d5.npz", "sim": "toy", "spacing": 5.0}}}
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump(spec))
    return {"name": "toy", "output": str(tmp_path / "runs"), "catalog": str(tmp_path / "catalog.yaml"),
            "data": {"inputs": ["d3", "d5"], "labels": "m",
                     "split": {"fractions": [0.5, 0.25, 0.25], "buffer": 0}},
            "model": {"depth": 2, "base_filters": 4},
            "training": {"crop": 8, "val_crop": 8, "batch_size": 2, "steps_per_epoch": 2,
                         "val_batches": 1, "epochs": 2, "mixed_precision": False, "xla": False,
                         **training},
            "evaluate": {"crop": 16, "margin": 4, "batch_size": 2}}


def test_tiny_run_writes_a_run_folder_and_resumes(tmp_path):
    cfg = _toy(tmp_path, loss={"name": "scce", "class_weights": "auto",
                               "thin_wall": {"thickness_mpc": 4.0, "weight": 3.0}})
    out = run(cfg)
    for f in ("config.yaml", "env.json", "split.json", "normalization.json", "class_weights.json",
              "thin_wall.json", "log.csv", "best.pt", "last.pt", "state.json", "test_scores.json",
              "class_curves.json"):
        assert (out / f).exists(), f
    log = (out / "log.csv").read_text().splitlines()
    assert len(log) == 3                                         # header and two epochs
    for column in ("loss", "sparse_categorical_accuracy", "val_loss", "val_mcc", "val_void_mcc",
                   "val_mcc_d3", "val_mcc_d5", "learning_rate"):
        assert column in log[0]
    scores = json.loads((out / "test_scores.json").read_text())
    assert set(scores) == {"d3", "d5"} and -1 <= scores["d3"]["mcc"] <= 1

    # Two more epochs: the run continues from epoch 2 with the same history.
    cfg["training"]["epochs"] = 4
    first = torch.load(out / "last.pt", weights_only=True)["model"]
    run(cfg)
    assert json.loads((out / "state.json").read_text())["epoch"] == 3
    assert len((out / "log.csv").read_text().splitlines()) == 5
    assert not all(torch.equal(first[k], v) for k, v in
                   torch.load(out / "last.pt", weights_only=True)["model"].items())


def test_tiny_runs_with_options(tmp_path):
    """Conditioning, deep supervision, strip pooling and Dice train and score."""
    cfg = _toy(tmp_path, loss={"name": "dice_scce"})
    cfg["model"] = {"depth": 3, "base_filters": 4, "conditioning": {"units": 4, "noise": 0.1},
                    "deep_supervision": True, "strip_pool": {"axes": ["z"], "length": 3}, "dropout": 0.1}
    out = run(cfg)
    assert json.loads((out / "test_scores.json").read_text())
    again = evaluate_run(out, margin=2)
    assert set(again) == {"d3", "d5"} and (out / "test_scores_margin2.json").exists()


def test_refused_settings(tmp_path):
    from deepvoid.config import load_config
    cfg = load_config(_toy(tmp_path))
    check_ported(cfg)
    for path, value in ((("training", "loss", "cldice"), {"weight": 0.3, "iterations": 5}),
                        (("model", "arch"), "unetr"), (("training", "distill"), {"teacher": "x"}),
                        (("data", "split", "method"), "rotated_subcubes")):
        bad = json.loads(json.dumps(cfg))
        d = bad
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value
        with pytest.raises(NotImplementedError):
            check_ported(bad)


def test_run_and_pretrained_predict_like_scoring(tmp_path):
    """Run.predict and Pretrained.from_run give the same scores as evaluation's predictions."""
    from deepvoid.catalog import Catalog

    from deepvoid_torch.pretrained import Pretrained
    from deepvoid_torch.runs import Run, find_runs

    cfg = _toy(tmp_path)
    out = run(cfg)
    catalog = Catalog(tmp_path / "catalog.yaml")
    r = Run(out, catalog)
    assert [x.name for x in find_runs(out.parent, catalog)] == ["toy"]
    scores = r.predict("d3")
    assert scores.shape == (32, 32, 32, 4) and np.allclose(scores.sum(-1), 1, atol=1e-5)
    p = Pretrained.from_run(out, catalog)
    vol = catalog.load("d3")
    direct = p.predict(vol.data, box_size=vol.box_size, spacing=3.0)
    assert np.abs(direct - scores).max() < 1e-5
    assert r.log["val_mcc"].shape == (2,) and r.finished


def test_torch_model_takes_keras_style_batches():
    from deepvoid_torch.models import UNet3D
    from deepvoid_torch.predict import TorchModel
    m = TorchModel(UNet3D(depth=2, base_filters=4, conditioning={"units": 4}))
    x = np.random.default_rng(0).standard_normal((2, 8, 8, 8, 1)).astype(np.float32)
    out = m.predict_on_batch({"density": x, "spacing": np.full((2, 1, 1, 1, 1), 5.0)})
    assert out.shape == (2, 8, 8, 8, 4)
    with pytest.raises(ValueError):
        m.predict_on_batch({"density": x, "spacing": np.array([3.0, 5.0])})


@pytest.mark.parametrize("variant", ["no channels", "channels", "conditioned, no distance, wedges",
                                     "conditioned, wedges"])
def test_tiny_radial_runs(tmp_path, variant):
    """Radial views of a 64^3 box (one shifted), on slabs or wedges, as deepvoid's test_line_of_sight."""
    from deepvoid.catalog import Catalog
    from deepvoid.split import Wedge, load_split

    from deepvoid_torch.pretrained import Pretrained
    from deepvoid_torch.runs import Run
    n, box = 64, 128.0
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 4, (n, n, n)).astype(np.uint8)
    save_volume(Volume(labels, box, {}), tmp_path / "m.npz")
    for name in ("a", "b"):
        save_volume(Volume(rng.random((n, n, n)).astype(np.float32) + 0.1, box, {}),
                    tmp_path / f"{name}.npz", dtype="float32")
    spec = {"simulations": {"toy": {"box_size": box}},
            "datasets": {"m": {"file": "m.npz", "sim": "toy", "field": "mask"},
                         "t/L3/rad": {"file": "a.npz", "sim": "toy", "spacing": 3.0,
                                      "rsd": "radial", "observer": [0, 0, 0]},
                         "t/L3/rad-shift": {"file": "b.npz", "sim": "toy", "spacing": 3.0,
                                            "rsd": "radial", "observer": [0, 0, 0],
                                            "grid_shift_cells": [0, 32, 32]}}}
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump(spec))
    wedges = variant.endswith("wedges")
    cfg = {"name": "toy_radial", "output": str(tmp_path / "runs"), "catalog": str(tmp_path / "catalog.yaml"),
           "data": {"inputs": ["t/L3/rad", "t/L3/rad-shift"], "labels": "m",
                    "split": ({"method": "wedges", "layout": "middle", "fractions": [0.66, 0.17, 0.17],
                               "buffer": 0} if wedges else {"buffer": 2, "fractions": [0.5, 0.25, 0.25]}),
                    "smoothing": {"sigma_spacing": 0.5},
                    "line_of_sight": {"observer": [0, 0, 0], "channels": variant != "no channels",
                                      "distance": "no distance" not in variant}},
           "model": {"depth": 2, "base_filters": 4,
                     "los_conditioning": ({"blocks": "all", "units": 4} if variant.startswith("conditioned")
                                          else None)},
           "training": {"crop": 16, "val_crop": 8, "batch_size": 2, "steps_per_epoch": 2,
                        "val_batches": 1, "epochs": 1, "mixed_precision": False, "xla": False},
           "evaluate": {"crop": 16, "margin": 4, "batch_size": 2}}
    out = run(cfg)
    scores = json.loads((out / "test_scores.json").read_text())
    assert set(scores) == {"t/L3/rad", "t/L3/rad-shift"}
    regions = load_split(json.loads((out / "split.json").read_text()))
    if wedges:
        assert all(isinstance(r, Wedge) for r in regions.values())
        test = regions["test"].mask(n)
        for name in scores:                     # every test voxel scored, in each view's own frame
            assert np.array(scores[name]["confusion_matrix"]).sum() == test.sum()
    for result in scores.values():
        assert set(result["subsets"]) == {"box_edge_0-10", "box_edge_10-20", "box_edge_>=20"}
    catalog = Catalog(tmp_path / "catalog.yaml")
    r = Run(out, catalog)
    if variant != "no channels":
        n_los = 4 if "no distance" not in variant else 3
        assert r.model.module.n_los == n_los or not r.model.module.los_blocks
    scores_run = r.predict("t/L3/rad")
    model = Pretrained.from_run(out, catalog, inputs=["t/L3/rad"])
    vol = catalog.load("t/L3/rad")
    direct = model.predict(vol.data, box_size=box, spacing=3.0)
    assert np.abs(direct - scores_run).max() < 1e-5
