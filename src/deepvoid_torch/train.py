"""Train and evaluate a model from a config, as ``deepvoid.train`` does with Keras.

    python -m deepvoid_torch.train configs/research/tng_dm_baseline.yaml
    python -m deepvoid_torch.train configs/research/tng_dm_baseline.yaml --seeds 12 13 14

or in a notebook, ``run("configs/....yaml")``. The configs are ``deepvoid``'s,
read with ``deepvoid.config.load_config`` and the same defaults, and the run
folder holds the same files as a Keras run, with PyTorch checkpoints in place
of Keras ones:

- ``config.yaml``, ``env.json``, ``split.json``, ``normalization.json``,
  ``class_weights.json`` (and ``thin_wall.json`` with thin-wall weights)
- ``log.csv``: one row per epoch, with the same columns as a Keras run's
- ``tensorboard/``: the logged values and a validation slice per epoch
- ``best.pt``: the model (averaged weights with EMA) at the best validation score
- ``last.pt``, ``state.json``: what a resumed run needs (raw weights, optimizer,
  loss scaler, averaged weights)
- ``test_scores.json``, ``class_curves.json``, ``test_figure.png``: from
  ``deepvoid.scoring.evaluate_box``, as for a Keras run

The data, split, normalization and targets come from
``deepvoid.run_setup.prepare``, and the scores from ``deepvoid.scoring``, so
they are computed by the same code for both frameworks. ``training.xla: true``
compiles the model with ``torch.compile``, PyTorch's own compiler (Keras uses
XLA). Settings not ported to PyTorch yet are refused by name
(:func:`check_ported`).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from deepvoid.catalog import Catalog
from deepvoid.config import (check_line_of_sight, check_unique_labels, load_config, n_los_channels,
                             save_config)
from deepvoid.evaluate import scores
from deepvoid.inputs import n_channels
from deepvoid.labels import CLASS_NAMES
from deepvoid.run_setup import _check_same_config, _label, _shift, prepare
from deepvoid.scoring import evaluate_box
from deepvoid.stopping import Stopper

from .losses import DeepSupervisionLoss, build_loss, deep_supervision_weights
from .models import UNet3D
from .optim import EMA, build_optimizer, clip_each, learning_rate, set_learning_rate
from .predict import load_model, predict_fn, save_model
from .sampler import CropSampler

PALETTE = np.array([[43, 108, 176], [154, 230, 180], [246, 173, 85], [197, 48, 48]],
                   dtype=np.uint8)  # void, wall, filament, halo, as deepvoid.callbacks
N_CLASSES = 4


def check_ported(cfg: dict) -> None:
    """Refuse settings deepvoid-torch can't train or score yet, naming them."""
    d, m, tr = cfg["data"], cfg["model"], cfg["training"]
    missing = []
    if d["survey"]:
        missing.append("data.survey")
    if d["subcubes"] is not None:
        missing.append("data.subcubes")
    if (d["split"].get("method") or "slabs") not in ("slabs", "wedges"):
        missing.append(f"data.split.method {d['split']['method']!r}")
    if m.get("arch", "unet") != "unet":
        missing.append(f"model.arch {m['arch']!r}")
    for key in ("distill", "init_from"):
        if tr[key]:
            missing.append(f"training.{key}")
    for key in ("distance", "instances", "cldice"):
        if tr["loss"].get(key):
            missing.append(f"training.loss.{key}")
    if tr["schedule"]["name"] == "plateau":
        missing.append("training.schedule 'plateau'")
    if missing:
        raise NotImplementedError(f"not ported to PyTorch yet: {', '.join(missing)}")


def architecture(cfg: dict) -> dict:
    """The ``UNet3D`` arguments for a config's ``model`` section."""
    m = cfg["model"]
    return dict(depth=m["depth"], base_filters=m["base_filters"], n_classes=N_CLASSES,
                in_channels=n_channels(cfg["data"]["smoothing"], cfg["data"]["line_of_sight"],
                                       cfg["data"]["survey"], cfg["data"].get("extra_channels")),
                batch_norm=m["batch_norm"], bn_momentum=m["bn_momentum"], dropout=m["dropout"],
                conditioning=m["conditioning"], deep_supervision=m["deep_supervision"],
                strip_pool=m["strip_pool"], los_conditioning=m.get("los_conditioning"),
                n_los=n_los_channels(cfg["data"]["line_of_sight"]))


def run(config, seed: int | None = None, catalog: Catalog | None = None) -> Path:
    """Train (or resume) one run, score it on the test slab, return its folder."""
    cfg = load_config(config)
    if seed is not None:
        cfg["seed"] = seed
        cfg["name"] = f"{cfg['name']}_seed{seed}"
    check_ported(cfg)
    tr = cfg["training"]
    catalog = Catalog.for_config(cfg, catalog)
    check_line_of_sight(cfg, catalog)
    check_unique_labels(cfg["data"]["inputs"])
    out = Path(cfg["output"]) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.keras").exists() or (out / "best.keras").exists():
        raise FileExistsError(f"{out} holds a Keras run; use a new name for a PyTorch run")

    resuming = tr["resume"] and (out / "state.json").exists() and (out / "last.pt").exists()
    if resuming:
        _check_same_config(cfg, out / "config.yaml")
        print(f"resuming {out}")
    elif (out / "state.json").exists():
        raise FileExistsError(f"{out} already has a run; use a new name or resume: true")
    save_config(cfg, out / "config.yaml")
    record_environment(out)

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    half = bool(tr["mixed_precision"]) and device.type == "cuda"

    # Data, split, normalization and targets: the same code as a Keras run.
    s = prepare(cfg, catalog, out, resuming)
    train_data = CropSampler(s.inputs, s.y, s.regions["train"], crop=tr["crop"],
                             batch_size=tr["batch_size"], steps_per_epoch=tr["steps_per_epoch"],
                             rotate=tr["rotate"], seed=cfg["seed"], spacings=s.spacings,
                             curriculum=tr["curriculum"], thin_wall=s.thin_wall,
                             line_of_sight=s.los, shifts=[_shift(catalog, n) for n in s.names],
                             data_device=tr["data_device"], device=device)
    if s.thin_wall is not None:
        if s.n_outputs > 1:
            raise ValueError("thin_wall weights do not work with deep supervision")
        (out / "thin_wall.json").write_text(json.dumps({
            **tr["loss"]["thin_wall"], "cell_mpc": s.cell,
            "thickness_cells": s.thin_wall["thickness_cells"],
            "share_tagged": {CLASS_NAMES[c]: v for c, v in train_data.thin_share.items()}},
            indent=1))
    # Fixed validation crops, the same number per input, kept in ordinary memory.
    val_batches = {}
    for i, name in enumerate(s.names):
        source = CropSampler([s.inputs[i]], [s.y[i]], s.regions["val"], crop=tr["val_crop"],
                             batch_size=tr["batch_size"], steps_per_epoch=tr["val_batches"],
                             rotate=False, seed=cfg["seed"] + 1,
                             spacings=[s.spacings[i]] if s.conditioned else None,
                             line_of_sight=s.los, shifts=[_shift(catalog, name)],
                             data_device="cpu", device="cpu")
        val_batches[_label(name)] = [source.batch_at(j) for j in range(len(source))]
        del source
    del s.inputs

    # Model, loss, optimizer: restored, or fresh.
    arch = architecture(cfg)
    model = UNet3D(**arch).to(device)
    loss_fn = build_loss(tr["loss"], s.class_weights).to(device)
    ds_losses, ds_weights = [], [1.0]
    if s.n_outputs > 1:
        ds_losses = [DeepSupervisionLoss(2 ** level, s.class_weights).to(device)
                     for level in range(1, s.n_outputs)]
        ds_weights = deep_supervision_weights(s.n_outputs)
    params = list(model.parameters())
    optimizer = build_optimizer(params, tr)
    # Dynamic loss scaling for float16, with Keras's settings (start at 2^15,
    # double after 2000 finite steps, halve after a step with inf or NaN).
    scaler = torch.amp.GradScaler(device.type, init_scale=2.0 ** 15, growth_interval=2000,
                                  enabled=half)
    ema = EMA(model, tr["ema"]) if tr["ema"] else None
    state = {}
    if resuming:
        last = torch.load(out / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        scaler.load_state_dict(last["scaler"])
        if ema is not None:
            ema.load_state_dict(last["ema"])
        state = json.loads((out / "state.json").read_text())
    forward_all = torch.compile(model.forward_all) if tr["xla"] else model.forward_all

    monitor = tr["early_stopping"]["monitor"]
    stopper = Stopper("min" if "loss" in monitor else "max", tr["early_stopping"]["patience"],
                      tr["early_stopping"]["min_delta"], state)
    rows = read_log(out / "log.csv")
    tb_local = Path(tempfile.gettempdir()) / "deepvoid_tensorboard" / cfg["name"]
    if resuming and (out / "tensorboard").exists() and not tb_local.exists():
        shutil.copytree(out / "tensorboard", tb_local)
    writer = _tensorboard(tb_local)

    steps, epochs = len(train_data), tr["epochs"]
    first_epoch = state.get("epoch", -1) + 1
    times = []
    if first_epoch >= epochs or stopper.should_stop:
        print("training already finished")
    for epoch in range(first_epoch, epochs):
        if stopper.should_stop:
            break
        start = time.time()
        train_data.set_epoch(epoch)
        model.train()
        total_loss = torch.zeros((), device=device)
        right = torch.zeros((), device=device)
        for i in range(steps):
            step = epoch * steps + i
            set_learning_rate(optimizer, learning_rate(step, tr))
            b = train_data.batch_at(step)
            with torch.autocast(device.type, dtype=torch.float16, enabled=half):
                outputs = forward_all(b.x, b.spacing)
            loss = loss_fn(outputs[0], b.y, b.weight) * ds_weights[0]
            for w, fn, o in zip(ds_weights[1:], ds_losses, outputs[1:]):
                loss = loss + w * fn(o, b.y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_each(params, tr["optimizer"].get("clipnorm"))
            scaler.step(optimizer)          # skipped if a gradient is inf or NaN
            scaler.update()
            if ema is not None:
                ema.update()
            total_loss += loss.detach()
            right += (outputs[0].detach().argmax(1) == b.y).float().mean()

        logs = {"loss": total_loss.item() / steps, "sparse_categorical_accuracy": right.item() / steps}
        with ema.swapped() if ema is not None else _nothing():
            logs.update(validate(model, val_batches, device, half, writer, epoch))
        logs["learning_rate"] = learning_rate((epoch + 1) * steps, tr)
        rows.append({"epoch": epoch, **logs})
        write_log(rows, out / "log.csv")
        if writer is not None:
            for k, v in logs.items():
                writer.add_scalar(k, v, epoch)
            writer.flush()

        if stopper.update(epoch, logs[monitor]):
            with ema.swapped() if ema is not None else _nothing():
                save_model(model, arch, out / "best.pt")
        _save_last(out, model, optimizer, scaler, ema)
        (out / "state.json").write_text(json.dumps(
            {"epoch": epoch, **stopper.state(), "monitor": monitor}, indent=2))
        if writer is not None:
            shutil.copytree(tb_local, out / "tensorboard", dirs_exist_ok=True)

        times.append(time.time() - start)
        st = stopper
        print(f"epoch {epoch}: {monitor} {logs[monitor]:.4f} (best {st.best:.4f} at epoch "
              f"{st.best_epoch}; {st.wait}/{st.patience} epochs without a gain of {st.min_delta})",
              flush=True)
        if len(times) <= 3:
            used = times[1:] or times       # the first epoch of a session includes compiling
            each = sum(used) / len(used)
            print(f"about {each / 60:.1f} min per epoch; at most "
                  f"{each * (epochs - epoch - 1) / 3600:.1f} h left to epoch {epochs}, "
                  "less with early stopping", flush=True)
        if st.should_stop:
            print(f"stopping: {monitor} has not improved by {st.min_delta} in {st.patience} epochs")
    if writer is not None:
        writer.close()

    evaluate_run(out, catalog)
    return out


@torch.no_grad()
def validate(model, val_batches: dict, device, half: bool, writer=None, epoch: int = 0) -> dict:
    """Validation scores on the fixed crops, as ``deepvoid.callbacks.Validation`` computes them.

    ``val_loss`` is the unweighted cross-entropy (scores clipped at 1e-7),
    ``val_accuracy``, ``val_mcc`` (four classes), ``val_void_mcc``,
    ``val_void_f1`` and ``val_halo_f1`` are pooled over every input, and
    with more than one input ``val_mcc_<label>`` and ``val_void_mcc_<label>``
    are added for each.
    """
    model.eval()
    total, nll, count, first, per_input = 0, 0.0, 0, None, {}
    for label, batches in val_batches.items():
        cm = torch.zeros(N_CLASSES * N_CLASSES, dtype=torch.int64, device=device)
        for b in batches:
            x, y = b.x.to(device), b.y.to(device)
            s = None if b.spacing is None else b.spacing.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=half):
                logits = model(x, s)
            p = torch.softmax(logits.float(), dim=1)
            pred = p.argmax(1)
            cm += torch.bincount((y * N_CLASSES + pred).flatten(), minlength=N_CLASSES ** 2)
            nll += float(-torch.log(p.gather(1, y.unsqueeze(1)).clamp(1e-7, 1.0)).sum())
            count += y.numel()
            if first is None:
                first = (y[0].cpu().numpy(), pred[0].cpu().numpy())
        cm = cm.reshape(N_CLASSES, N_CLASSES).cpu().numpy()       # rows: truth, columns: prediction
        per_input[label] = scores(cm)
        total = total + cm
    model.train()
    s = scores(total)
    logs = {"val_loss": nll / count, "val_accuracy": s["accuracy"], "val_mcc": s["mcc"],
            "val_void_mcc": s["void_mcc"], "val_void_f1": s["void_f1"], "val_halo_f1": s["halo_f1"]}
    if len(per_input) > 1:
        logs.update({f"val_mcc_{k}": v["mcc"] for k, v in per_input.items()})
        logs.update({f"val_void_mcc_{k}": v["void_mcc"] for k, v in per_input.items()})
    if writer is not None and first is not None:
        k = first[0].shape[0] // 2
        image = np.concatenate([PALETTE[first[0][k]], PALETTE[first[1][k]]], axis=0)
        writer.add_image("validation slice: truth (top), prediction (bottom)", image, epoch,
                         dataformats="HWC")
    return logs


def evaluate_run(out: str | Path, catalog: Catalog | None = None, **overrides) -> dict:
    """Predict each input's whole box with ``best.pt`` and score the test slab.

    The same scoring as ``deepvoid.train.evaluate_run`` for a box run
    (``deepvoid.scoring.evaluate_box``), with the same files written.
    Keyword arguments override the run's ``evaluate`` settings, and then go
    into the file names so the originals are kept. A run trained with mixed
    precision predicts in float16, as a Keras run saved with that policy does.
    """
    out = Path(out)
    cfg = load_config(out / "config.yaml")
    check_ported(cfg)
    unknown = set(overrides) - set(cfg["evaluate"])
    if unknown:
        raise KeyError(f"unknown evaluate settings {sorted(unknown)}")
    cfg["evaluate"].update(overrides)
    catalog = Catalog.for_config(cfg, catalog)
    model = load_model(out / "best.pt")
    predict = predict_fn(model, half=bool(cfg["training"]["mixed_precision"]))
    return evaluate_box(out, cfg, catalog, predict, model.conditioned, overrides)


def run_seeds(config, seeds: list[int], catalog: Catalog | None = None) -> dict:
    """Run one config with several seeds; return mean and std of each test score."""
    outs = [run(config, seed=s, catalog=catalog) for s in seeds]
    per_seed = [json.loads((o / "test_scores.json").read_text()) for o in outs]
    summary = {}
    for name in per_seed[0]:
        keys = [k for k, v in per_seed[0][name].items() if isinstance(v, (int, float))]
        values = {k: np.array([r[name][k] for r in per_seed]) for k in keys}
        summary[name] = {k: {"mean": float(v.mean()),
                             "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
                         for k, v in values.items()}
    return summary


def environment() -> dict:
    """The machine a run is on: GPU model(s), library versions, time (UTC)."""
    import datetime
    import platform
    from importlib.metadata import version

    def _version(package):
        try:
            return version(package)
        except Exception:
            return None
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {"started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "framework": "pytorch", "gpu": gpus, "python": platform.python_version(),
            "torch": torch.__version__, "deepvoid": _version("deepvoid"),
            "deepvoid_torch": _version("deepvoid-torch")}


def record_environment(out: Path) -> dict:
    """Append this session's :func:`environment` to ``env.json`` (one entry per session)."""
    path = out / "env.json"
    sessions = json.loads(path.read_text()) if path.exists() else []
    entry = environment()
    sessions.append(entry)
    path.write_text(json.dumps(sessions, indent=1))
    print(f"GPU: {', '.join(entry['gpu']) or 'none'}")
    return entry


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [{k: float(v) if k != "epoch" else int(float(v)) for k, v in row.items() if v}
                for row in csv.DictReader(f)]


def write_log(rows: list[dict], path: Path) -> None:
    """Write the whole log again, through a temporary file, so the copy on Drive is always complete."""
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _save_last(out, model, optimizer, scaler, ema) -> None:
    tmp = out / "last.pt.tmp"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "ema": ema.state_dict() if ema is not None else None},
               tmp)
    os.replace(tmp, out / "last.pt")


def _tensorboard(log_dir: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        print("tensorboard is not installed: no TensorBoard logs")
        return None
    return SummaryWriter(str(log_dir))


class _nothing:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def main():
    parser = argparse.ArgumentParser(description="Train a DeepVoid model from a config, with PyTorch.")
    parser.add_argument("config")
    parser.add_argument("--seeds", type=int, nargs="*")
    args = parser.parse_args()
    if args.seeds:
        print(json.dumps(run_seeds(args.config, args.seeds), indent=2))
    else:
        print(run(args.config))


if __name__ == "__main__":
    main()
