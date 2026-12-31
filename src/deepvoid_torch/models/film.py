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

The same FiLM layer conditions on the line of sight, with one embedding per
voxel (``LineOfSightEmbedding``), as SPADE (Park et al. 2019) conditions on a
layout map at the normalization layers.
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


class LineOfSightEmbedding(nn.Module):
    """Per-voxel embedding of the line-of-sight channels (unit vector, distance).

    Two dense layers with SiLU applied at every voxel, as
    ``deepvoid.models.film.LineOfSightEmbedding``; the same module embeds the
    channels averaged to each block's resolution. Input and output are
    channels-first, (batch, channels, x, y, z).
    """

    def __init__(self, n_los: int = 4, units: int = 32):
        super().__init__()
        self.units = int(units)
        self.dense1 = _glorot(nn.Linear(n_los, self.units))
        self.dense2 = _glorot(nn.Linear(self.units, self.units))

    def forward(self, los: torch.Tensor) -> torch.Tensor:
        h = los.movedim(1, -1)                     # Linear acts on the last axis
        return F.silu(self.dense2(F.silu(self.dense1(h)))).movedim(-1, 1)


class FiLM(nn.Module):
    """Scale and shift each channel of ``x`` by amounts computed from an embedding.

    The embedding is one vector per sample, (batch, units), broadcast over the
    grid, or one per voxel, (batch, units, x, y, z), at ``x``'s resolution.
    """

    def __init__(self, channels: int, units: int):
        super().__init__()
        self.channels = int(channels)
        self.proj = nn.Linear(units, 2 * self.channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        if embedding.dim() == 2:
            gamma, beta = self.proj(embedding).to(x.dtype).chunk(2, dim=1)
            shape = (-1, self.channels, 1, 1, 1)
            return x * (1.0 + gamma.reshape(shape)) + beta.reshape(shape)
        gb = self.proj(embedding.movedim(1, -1)).movedim(-1, 1).to(x.dtype)
        gamma, beta = gb.chunk(2, dim=1)
        return x * (1.0 + gamma) + beta
