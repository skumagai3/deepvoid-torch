"""Optimizer, learning-rate schedule, gradient clipping and weight averaging.

Each piece follows what Keras does in a ``deepvoid`` run, so a config means
the same thing in both:

- AdamW or Adam with Keras's epsilon (1e-7; PyTorch's default is 1e-8).
  Weight decay is decoupled in both and applied to every weight, batch-norm
  scales and biases included, as Keras does with no exclusions set.
- :func:`learning_rate`: Keras's ``CosineDecay`` with linear warmup from 0,
  or a constant rate. Step ``s`` (counted from 0) trains at
  ``learning_rate(s)``, as in Keras, where the schedule reads the
  optimizer's step count before it is incremented.
- :func:`clip_each`: ``clipnorm`` scales each weight's gradient so its own
  norm is at most ``clipnorm``, as Keras's ``clipnorm`` does
  (``g * c / max(|g|, c)``). PyTorch's usual ``clip_grad_norm_`` clips the
  norm of all gradients together, which is Keras's ``global_clipnorm``.
- :class:`EMA`: the exponential moving average of ``deepvoid.callbacks.EMA``,
  over every float weight and batch-norm statistic.

One difference remains in AdamW: Keras adds epsilon to sqrt(v) before the
bias correction, PyTorch after it, so Keras's epsilon is effectively
epsilon / sqrt(1 - beta_2^t) in PyTorch's form. With epsilon = 1e-7 this only
matters for weights whose gradients are close to 1e-7 in size.
"""

from __future__ import annotations

import contextlib
import math

import torch


def build_optimizer(params, cfg: dict) -> torch.optim.Optimizer:
    """The optimizer of ``training.optimizer``, at learning rate 1 (the schedule sets it)."""
    opt = cfg["optimizer"]
    if opt["name"] == "adamw":
        return torch.optim.AdamW(params, lr=1.0, weight_decay=opt["weight_decay"], eps=1e-7)
    if opt["name"] == "adam":
        return torch.optim.Adam(params, lr=1.0, eps=1e-7)
    raise ValueError("optimizer must be 'adamw' or 'adam'")


def learning_rate(step: int, cfg: dict) -> float:
    """The learning rate at training step ``step`` (from 0), as Keras's schedule gives it."""
    opt, sched = cfg["optimizer"], cfg["schedule"]
    target = float(opt["learning_rate"])
    if sched["name"] == "constant":
        return target
    if sched["name"] != "cosine":
        raise ValueError("schedule must be 'cosine' or 'constant' ('plateau' is for data.subcubes)")
    total = cfg["epochs"] * cfg["steps_per_epoch"]
    warmup = sched["warmup_epochs"] * cfg["steps_per_epoch"]
    decay = max(total - warmup, 1)
    step = min(step, decay + warmup)
    if step < warmup:
        return target * step / warmup
    cosine = 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / decay))
    alpha = sched["min_lr_ratio"]
    return target * ((1.0 - alpha) * cosine + alpha)


def set_learning_rate(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


@torch.no_grad()
def clip_each(params, clipnorm: float | None) -> None:
    """Scale each gradient to norm at most ``clipnorm`` (Keras's ``clipnorm``)."""
    if not clipnorm:
        return
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    norms = torch._foreach_norm(grads)
    scales = [clipnorm / torch.clamp(n, min=clipnorm) for n in norms]
    torch._foreach_mul_(grads, scales)


class EMA:
    """Exponential moving average of the model's float weights and batch-norm statistics.

    After every step, ``shadow = d * shadow + (1 - d) * weights``, with the
    decay d = min(decay, (1 + t) / (10 + t)) at step t = 1, 2, ..., as in
    ``deepvoid.callbacks.EMA``. The averaged weights are used for validation
    and for the saved best model; training continues on the raw weights.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.step = 0
        self.tensors = {k: v for k, v in model.state_dict().items() if v.is_floating_point()}
        self.shadow = {k: v.detach().clone().float() for k, v in self.tensors.items()}

    @torch.no_grad()
    def update(self) -> None:
        self.step += 1
        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        for k, v in self.tensors.items():
            self.shadow[k].mul_(d).add_(v.float(), alpha=1.0 - d)

    @contextlib.contextmanager
    def swapped(self):
        """Temporarily put the averaged weights into the model."""
        raw = {k: v.detach().clone() for k, v in self.tensors.items()}
        with torch.no_grad():
            for k, v in self.tensors.items():
                v.copy_(self.shadow[k])
        try:
            yield
        finally:
            with torch.no_grad():
                for k, v in self.tensors.items():
                    v.copy_(raw[k])

    def state_dict(self) -> dict:
        return {"step": self.step, "shadow": self.shadow}

    def load_state_dict(self, state: dict) -> None:
        self.step = int(state["step"])
        for k, v in state["shadow"].items():
            self.shadow[k].copy_(v)
