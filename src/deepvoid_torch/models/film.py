"""Conditioning the U-Net on tracer spacing (FiLM), as ``deepvoid.models.film``.

The network is told the mean tracer spacing lambda = n^(-1/3) of its input.
A small network turns log(lambda) into an embedding, and in every
convolution block, after normalization, each feature map is scaled and
shifted by amounts computed from that embedding (feature-wise linear
modulation, Perez et al. 2018):

    x -> x * (1 + gamma(e)) + beta(e)

The layers producing gamma and beta start at zero, so an untrained
conditioned model behaves exactly like the plain U-Net.

Here the spacing is a tensor of shape (batch,), one value per sample, and the
embedding (batch, units); FiLM reshapes gamma and beta to (batch, channels,
1, 1, 1) so they broadcast over the grid. In Keras both carry the grid's
axes as length-1 dimensions instead, (batch, 1, 1, 1, units).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _glorot(layer: nn.Linear) -> nn.Linear:
    """Keras's Dense initialization: Glorot (Xavier) uniform weights, zero bias."""
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class SpacingEmbedding(nn.Module):
    """log(lambda) -> embedding of size ``units``, with optional training noise.

    ``noise`` is the standard deviation of a random factor exp(N(0, noise))
    applied to lambda in training mode only, so the model cannot depend on
    the exact value it was given; 0.1 is about a 10% scatter. ``seed`` is
    accepted for configs written for Keras and not used: PyTorch draws the
    noise from its global random state.
    """

    def __init__(self, units: int = 32, noise: float = 0.0, seed: int | None = None):
        super().__init__()
        self.units, self.noise = int(units), float(noise)
        self.dense1 = _glorot(nn.Linear(1, self.units))
        self.dense2 = _glorot(nn.Linear(self.units, self.units))

    def forward(self, spacing: torch.Tensor) -> torch.Tensor:
        log_lam = torch.log(spacing.float().reshape(-1, 1).clamp(min=1e-3))
        if self.training and self.noise > 0:
            log_lam = log_lam + self.noise * torch.randn_like(log_lam)
        return F.silu(self.dense2(F.silu(self.dense1(log_lam))))


class FiLM(nn.Module):
    """Scale and shift each channel of ``x`` by amounts computed from an embedding."""

    def __init__(self, channels: int, units: int):
        super().__init__()
        self.channels = int(channels)
        self.proj = nn.Linear(units, 2 * self.channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.proj(embedding).to(x.dtype).chunk(2, dim=1)
        shape = (-1, self.channels, 1, 1, 1)
        return x * (1.0 + gamma.reshape(shape)) + beta.reshape(shape)
