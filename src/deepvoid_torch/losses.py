"""Losses, written to compute the same thing as ``deepvoid.losses``.

The model returns logits; these losses take logits, turn them into softmax
scores in float32, and from there follow the Keras losses step by step,
including their clipping of the scores before the log. Each loss is the mean
over every voxel of the batch, which is what Keras's default reduction
("sum_over_batch_size") does.

Voxel weights (``training.loss.thin_wall``) work as Keras's ``sample_weight``
does: each voxel's loss is multiplied by its weight and the sum is divided by
the number of voxels, not by the sum of the weights.

Tensors are channels-first: logits (batch, classes, x, y, z), targets
(batch, x, y, z) of class indices, weights (batch, x, y, z).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-7      # Keras's clipping of the scores (see deepvoid.losses)

NOT_PORTED = ("cldice",)        # training.loss settings deepvoid-torch can't train yet


def _scores(logits: torch.Tensor) -> torch.Tensor:
    """Softmax scores in float32."""
    return torch.softmax(logits.float(), dim=1)


def _reduce(voxel_loss: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """Mean over all voxels, each loss times its weight if given (as Keras's sample_weight)."""
    if weight is not None:
        voxel_loss = voxel_loss * weight.float()
    return voxel_loss.mean()


class WeightedSCCE(nn.Module):
    """Sparse categorical cross-entropy with optional per-class weights.

    With ``void_weight`` > 0, adds that multiple of the void-vs-rest binary
    cross-entropy of the void score (class 0) at every voxel.
    """

    def __init__(self, class_weights=None, void_weight: float = 0.0):
        super().__init__()
        weights = None if class_weights is None else torch.tensor(
            [float(w) for w in class_weights])
        self.register_buffer("class_weights", weights)
        self.void_weight = float(void_weight)

    def voxel_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """The loss at every voxel, (batch, x, y, z)."""
        p = _scores(logits).clamp(EPS, 1.0 - EPS)
        target = target.long()
        ce = -torch.log(p.gather(1, target.unsqueeze(1))).squeeze(1)
        if self.class_weights is not None:
            ce = ce * self.class_weights[target]
        if self.void_weight:
            is_void = (target == 0).float()
            s_void = p[:, 0]
            bce = -(is_void * torch.log(s_void) + (1.0 - is_void) * torch.log(1.0 - s_void))
            ce = ce + self.void_weight * bce
        return ce

    def forward(self, logits: torch.Tensor, target: torch.Tensor,
                weight: torch.Tensor | None = None) -> torch.Tensor:
        return _reduce(self.voxel_loss(logits, target), weight)


class DiceSCCE(WeightedSCCE):
    """Weighted cross-entropy plus ``dice_weight`` times the soft Dice loss.

    The Dice term is 1 minus the mean soft Dice score over classes, computed
    over the whole batch, so every class counts equally however rare it is.
    Its scores are not clipped, as in Keras. As in Keras, the Dice term is
    added to every voxel's loss before the voxel weights are applied, so with
    voxel weights it counts mean(weight) times.
    """

    def __init__(self, class_weights=None, dice_weight: float = 1.0, n_classes: int = 4,
                 void_weight: float = 0.0):
        super().__init__(class_weights, void_weight)
        self.dice_weight = float(dice_weight)
        self.n_classes = int(n_classes)

    def voxel_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = super().voxel_loss(logits, target)
        p = _scores(logits)
        t = F.one_hot(target.long(), self.n_classes).movedim(-1, 1).float()
        axes = (0, 2, 3, 4)
        intersection = (p * t).sum(axes)
        total = p.sum(axes) + t.sum(axes)
        dice = (2.0 * intersection + 1.0) / (total + 1.0)
        return ce + self.dice_weight * (1.0 - dice.mean())


class DeepSupervisionLoss(nn.Module):
    """Cross-entropy for an output ``factor`` times coarser than the labels.

    The target for each coarse cell is the fraction of each class among the
    factor^3 full-resolution voxels it covers (the one-hot labels averaged
    over the block). Per-class weights, if given, weight each cell by
    sum_c fraction_c * weight_c. Scores are clipped below at 1e-7 only, as in
    Keras.
    """

    def __init__(self, factor: int, class_weights=None, n_classes: int = 4):
        super().__init__()
        self.factor = int(factor)
        weights = None if class_weights is None else torch.tensor(
            [float(w) for w in class_weights])
        self.register_buffer("class_weights", weights)
        self.n_classes = int(n_classes)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        t = F.one_hot(target.long(), self.n_classes).movedim(-1, 1).float()
        t = F.avg_pool3d(t, self.factor, stride=self.factor)
        p = _scores(logits).clamp(min=EPS, max=1.0)
        ce = -(t * torch.log(p)).sum(1)
        if self.class_weights is not None:
            ce = ce * (t * self.class_weights.view(1, -1, 1, 1, 1)).sum(1)
        return ce.mean()


def deep_supervision_weights(depth: int) -> list[float]:
    """Loss weights for the outputs at factors 1, 2, ..., 2^(depth-1): 1, 1/2, ... normalized."""
    w = [2.0 ** -level for level in range(depth)]
    return [x / sum(w) for x in w]


def build_loss(cfg: dict, class_weights) -> nn.Module:
    """The loss named in a run config's ``training.loss``, as ``deepvoid.losses.build_loss`` builds it."""
    not_ported = [k for k in NOT_PORTED if cfg.get(k)]
    if not_ported:
        raise NotImplementedError(f"training.loss settings not ported to PyTorch yet: {', '.join(not_ported)}")
    name = cfg["name"]
    void_weight = cfg.get("void_weight", 0.0)
    if name == "scce":
        return WeightedSCCE(class_weights, void_weight=void_weight)
    if name == "dice_scce":
        return DiceSCCE(class_weights, dice_weight=cfg["dice_weight"], void_weight=void_weight)
    raise ValueError(f"unknown loss {name!r}; use 'scce' or 'dice_scce'")
