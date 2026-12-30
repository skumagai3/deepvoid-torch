"""The losses must match deepvoid.losses in value and gradient.

Compared with the Keras losses on Keras's PyTorch backend, so gradients of
both can be taken with PyTorch. Skipped if Keras is not installed.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import pytest
import torch

pytest.importorskip("keras")
keras_losses = pytest.importorskip("deepvoid.losses")

from deepvoid_torch import losses

WEIGHTS = [0.5, 1.0, 2.0, 6.0]
CASES = [
    ("scce", dict()),
    ("scce", dict(class_weights=WEIGHTS)),
    ("scce", dict(class_weights=WEIGHTS, void_weight=0.5)),
    ("dice_scce", dict(class_weights=WEIGHTS, dice_weight=1.0)),
    ("dice_scce", dict(dice_weight=0.5, void_weight=0.3)),
]
KERAS = {"scce": "WeightedSCCE", "dice_scce": "DiceSCCE"}
TORCH = {"scce": losses.WeightedSCCE, "dice_scce": losses.DiceSCCE}


def _batch():
    torch.manual_seed(0)
    logits = 3 * torch.randn(2, 4, 8, 8, 8)
    target = torch.randint(0, 4, (2, 8, 8, 8))
    # confidently wrong voxels, where the Keras clipping of the scores matters
    logits[0, :, 0, 0, :4] = torch.tensor([30.0, -10, -10, -10])[:, None]
    target[0, 0, 0, :4] = 3
    # thin-wall style voxel weights: 3 on some voxels, 1 elsewhere
    weight = 1.0 + 2.0 * (torch.rand(2, 8, 8, 8) < 0.2).float()
    return logits, target, weight


def _channels_last(t):
    return t.permute(0, 2, 3, 4, 1)


def _compare(keras_fn, torch_fn, logits):
    k_logits = logits.clone().requires_grad_()
    t_logits = logits.clone().requires_grad_()
    k, t = keras_fn(k_logits), torch_fn(t_logits)
    k.backward()
    t.backward()
    assert abs(k.item() - t.item()) < 1e-5 * max(1.0, abs(k.item()))
    assert (k_logits.grad - t_logits.grad).abs().max() < 1e-6


@pytest.mark.parametrize("name, args", CASES)
@pytest.mark.parametrize("weighted", [False, True])
def test_same_value_and_gradient_as_keras(name, args, weighted):
    logits, target, weight = _batch()
    w = weight if weighted else None
    keras_loss = getattr(keras_losses, KERAS[name])(**args)
    torch_loss = TORCH[name](**args)
    _compare(lambda z: keras_loss(target, _channels_last(torch.softmax(z, 1)), sample_weight=w),
             lambda z: torch_loss(z, target, w), logits)


@pytest.mark.parametrize("factor", [2, 4])
@pytest.mark.parametrize("class_weights", [None, WEIGHTS])
def test_deep_supervision_matches_keras(factor, class_weights):
    _, target, _ = _batch()
    torch.manual_seed(1)
    logits = 3 * torch.randn(2, 4, 8 // factor, 8 // factor, 8 // factor)
    keras_loss = keras_losses.DeepSupervisionLoss(factor, class_weights)
    torch_loss = losses.DeepSupervisionLoss(factor, class_weights)
    _compare(lambda z: keras_loss(target, _channels_last(torch.softmax(z, 1))),
             lambda z: torch_loss(z, target), logits)


def test_deep_supervision_weights():
    for depth in (3, 4, 5):
        assert losses.deep_supervision_weights(depth) == keras_losses.deep_supervision_weights(depth)


def test_build_loss():
    assert isinstance(losses.build_loss({"name": "scce"}, None), losses.WeightedSCCE)
    loss = losses.build_loss({"name": "dice_scce", "dice_weight": 0.5}, WEIGHTS)
    assert isinstance(loss, losses.DiceSCCE) and loss.dice_weight == 0.5
    with pytest.raises(ValueError):
        losses.build_loss({"name": "focal"}, None)
    with pytest.raises(NotImplementedError):
        losses.build_loss({"name": "scce", "cldice": {"weight": 0.3, "iterations": 5}}, None)
