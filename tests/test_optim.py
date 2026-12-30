"""Optimizer, schedule, clipping and EMA against Keras (on its PyTorch backend)."""

import math
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np
import pytest
import torch

from deepvoid.config import DEFAULTS

from deepvoid_torch.optim import EMA, build_optimizer, clip_each, learning_rate, set_learning_rate

TR = {**DEFAULTS["training"], "epochs": 10, "steps_per_epoch": 20}


def test_learning_rate_matches_keras_cosine_decay():
    keras = pytest.importorskip("keras")
    total, warmup = TR["epochs"] * TR["steps_per_epoch"], TR["schedule"]["warmup_epochs"] * TR["steps_per_epoch"]
    sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0, decay_steps=total - warmup, alpha=TR["schedule"]["min_lr_ratio"],
        warmup_target=TR["optimizer"]["learning_rate"], warmup_steps=warmup)
    for step in [0, 1, 30, 59, 60, 61, 100, 199, 200, 250]:
        assert math.isclose(learning_rate(step, TR), float(sched(step)), rel_tol=1e-5, abs_tol=1e-12)
    assert learning_rate(0, {**TR, "schedule": {"name": "constant"}}) == TR["optimizer"]["learning_rate"]


def test_adamw_steps_match_keras():
    """Three AdamW steps with clipnorm and weight decay, from the same weights and gradients."""
    keras = pytest.importorskip("keras")
    rng = np.random.default_rng(0)
    w0 = [rng.standard_normal((4, 3)).astype(np.float32), rng.standard_normal(3).astype(np.float32)]
    grads = [[(s * rng.standard_normal(w.shape)).astype(np.float32) for w in w0] for s in (0.1, 5.0, 1.0)]
    lrs = [1e-3, 5e-4, 2e-4]
    kv = [keras.Variable(w) for w in w0]
    kopt = keras.optimizers.AdamW(learning_rate=lrs[0], weight_decay=1e-2, clipnorm=1.0)
    params = [torch.nn.Parameter(torch.tensor(w)) for w in w0]
    topt = build_optimizer(params, {"optimizer": {"name": "adamw", "weight_decay": 1e-2}})
    for g, lr in zip(grads, lrs):
        kopt.learning_rate = lr
        kopt.apply([torch.tensor(a) for a in g], kv)
        for p, a in zip(params, g):
            p.grad = torch.tensor(a)
        set_learning_rate(topt, lr)
        clip_each(params, 1.0)
        topt.step()
    for k, p in zip(kv, params):
        assert np.abs(np.asarray(k.value.detach()) - p.detach().numpy()).max() < 1e-6


def test_clip_each_clips_each_tensor_on_its_own():
    a = torch.nn.Parameter(torch.zeros(4))
    b = torch.nn.Parameter(torch.zeros(4))
    a.grad, b.grad = torch.tensor([3.0, 4.0, 0, 0]), torch.tensor([0.3, 0.4, 0, 0])
    clip_each([a, b], 1.0)
    assert torch.allclose(a.grad, torch.tensor([0.6, 0.8, 0, 0]))     # norm 5 -> 1
    assert torch.allclose(b.grad, torch.tensor([0.3, 0.4, 0, 0]))     # norm 0.5: unchanged


def test_ema_ramp_swap_and_batch_norm_statistics():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    ema = EMA(model, decay=0.999)
    assert "1.running_mean" in ema.shadow and "1.num_batches_tracked" not in ema.shadow
    start = model[0].weight.detach().clone()
    with torch.no_grad():
        model[0].weight.add_(1.0)
    ema.update()                                    # t = 1: d = 2 / 11
    d = 2 / 11
    assert torch.allclose(ema.shadow["0.weight"], d * start + (1 - d) * (start + 1))
    raw = model[0].weight.detach().clone()
    with ema.swapped():
        assert torch.allclose(model[0].weight, ema.shadow["0.weight"])
    assert torch.equal(model[0].weight, raw)
