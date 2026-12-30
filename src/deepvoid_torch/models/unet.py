"""3D U-Net for voxel-wise classification, as ``deepvoid.models.unet``.

Tensors are channels-first, (batch, channels, x, y, z), as PyTorch expects.
Batch norm and initialization are set to match the Keras model (see the
README). The model returns logits; the softmax is applied where class
scores are needed.

Options, all off by default as in ``deepvoid``: spacing conditioning (FiLM,
``conditioning``), dropout after the bottleneck, strip pooling after the
bottleneck (``strip_pool``) and deep supervision. Line-of-sight
conditioning, the distance head and the instance heads are not ported yet.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .film import FiLM, SpacingEmbedding


def _glorot(conv: nn.Module) -> nn.Module:
    """Keras's convolution initialization: Glorot (Xavier) uniform weights, zero bias."""
    nn.init.xavier_uniform_(conv.weight)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)
    return conv


class ConvBlock(nn.Module):
    """Two 3x3x3 convolutions, each followed by batch norm, FiLM if conditioned, and ReLU.

    ``bn_momentum`` is given in the Keras convention (the weight on the old
    running value, 0.99 by default) and converted to PyTorch's (the weight
    on the new batch value). ``embedding_units``: the size of the spacing
    embedding for a conditioned model, else None.
    """

    def __init__(self, in_channels: int, filters: int, batch_norm: bool = True,
                 bn_momentum: float = 0.99, embedding_units: int | None = None):
        super().__init__()
        self.conv1 = _glorot(nn.Conv3d(in_channels, filters, 3, padding=1, bias=not batch_norm))
        self.conv2 = _glorot(nn.Conv3d(filters, filters, 3, padding=1, bias=not batch_norm))
        if batch_norm:
            self.bn1 = nn.BatchNorm3d(filters, eps=1e-3, momentum=1 - bn_momentum)
            self.bn2 = nn.BatchNorm3d(filters, eps=1e-3, momentum=1 - bn_momentum)
        else:
            self.bn1 = self.bn2 = nn.Identity()
        self.film1 = self.film2 = None
        if embedding_units is not None:
            self.film1 = FiLM(filters, embedding_units)
            self.film2 = FiLM(filters, embedding_units)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor | None = None) -> torch.Tensor:
        for conv, bn, film in ((self.conv1, self.bn1, self.film1), (self.conv2, self.bn2, self.film2)):
            x = bn(conv(x))
            if film is not None:
                x = film(x, embedding)
            x = torch.relu(x)
        return x


class StripContext(nn.Module):
    """Context averaged along long, narrow strips (Hou et al. 2020, in 3D).

    For each axis, the features are averaged over a window of ``length``
    cells along that axis (1 cell across the others), then mixed across the
    other two axes by a 3x3 convolution. The strips are summed, passed
    through a ReLU and a 1x1x1 convolution that starts at zero, and added to
    the input, so the block starts as the identity. The average leaves the
    padding out, as Keras's "same" average pooling does, also when the window
    is longer than the features; ``length`` must be odd
    (``deepvoid.config.check_strip_pool``).
    """

    def __init__(self, channels: int, axes, length: int):
        super().__init__()
        if length % 2 != 1:
            raise ValueError("strip_pool length must be odd")
        self.axes, self.length = list(axes), int(length)
        for axis in self.axes:
            kernel = {"x": (1, 3, 3), "y": (3, 1, 3), "z": (3, 3, 1)}[axis]
            padding = tuple(k // 2 for k in kernel)
            self.add_module(f"conv_{axis}", _glorot(nn.Conv3d(channels, channels, kernel, padding=padding)))
        self.out = nn.Conv3d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = 0
        ones = torch.ones((1, 1) + x.shape[2:], dtype=x.dtype, device=x.device)
        for axis in self.axes:
            window = tuple(self.length if a == axis else 1 for a in "xyz")
            half = self.length // 2
            pad = [0, 0, 0, 0, 0, 0]               # F.pad order: z, y, x, each (before, after)
            pad[2 * (2 - "xyz".index(axis)):2 * (2 - "xyz".index(axis)) + 2] = [half, half]
            # Sum over the window of the zero-padded features, divided by the number of
            # real cells in it. PyTorch's own count_include_pad=False does the same but
            # refuses a window longer than the features, which Keras allows.
            total = F.avg_pool3d(F.pad(x, pad), window, stride=1)
            count = F.avg_pool3d(F.pad(ones, pad), window, stride=1)
            s = s + self.get_submodule(f"conv_{axis}")(total / count)
        return x + self.out(torch.relu(s))


class UNet3D(nn.Module):
    """3D U-Net returning class logits (scores before the softmax).

    Same layout and weight names as ``deepvoid.models.unet3d``: encoder
    blocks ``enc0`` ... ``enc{depth-2}``, the ``bottom`` block, then for
    each level an upsampling layer ``dec{level}_up`` and a block
    ``dec{level}``, and the 1x1x1 output convolution ``logits``. The input
    is (batch, in_channels, x, y, z), with each side divisible by
    2^(depth - 1).

    ``conditioning`` (e.g. ``{"units": 32, "noise": 0.1}``): the model also
    takes the tracer spacing of each sample, ``spacing`` of shape (batch,),
    and every block is conditioned on it (``film.py``). ``dropout``: element-wise
    dropout after the bottleneck, as Keras's ``Dropout``. ``strip_pool``
    (``{"axes": [...], "length": n}``): a :class:`StripContext` after the
    bottleneck. ``deep_supervision``: extra 1x1x1 heads ``ds1`` ...
    ``ds{depth-1}`` on the coarser decoder levels, returned by
    :meth:`forward_all` for training; :meth:`forward` returns the
    full-resolution logits alone, as Keras's ``main_output`` does.
    """

    def __init__(self, depth: int = 4, base_filters: int = 16, n_classes: int = 4,
                 in_channels: int = 1, batch_norm: bool = True, bn_momentum: float = 0.99,
                 dropout: float = 0.0, conditioning: dict | None = None,
                 deep_supervision: bool = False, strip_pool: dict | None = None):
        super().__init__()
        self.depth = depth
        self.conditioned = conditioning is not None
        self.deep_supervision = bool(deep_supervision)
        units = None
        if self.conditioned:
            self.spacing_embedding = SpacingEmbedding(**conditioning)
            units = self.spacing_embedding.units
        block = dict(batch_norm=batch_norm, bn_momentum=bn_momentum, embedding_units=units)
        channels = in_channels
        for level in range(depth - 1):
            filters = base_filters * 2 ** level
            self.add_module(f"enc{level}", ConvBlock(channels, filters, **block))
            channels = filters
        filters = base_filters * 2 ** (depth - 1)
        self.bottom = ConvBlock(channels, filters, **block)
        self.bottom_strip = (StripContext(filters, strip_pool["axes"], strip_pool["length"])
                             if strip_pool else None)
        self.bottom_dropout = nn.Dropout(dropout) if dropout else None
        coarse_channels = {depth - 1: filters}
        channels = filters
        for level in reversed(range(depth - 1)):
            filters = base_filters * 2 ** level
            up = _glorot(nn.ConvTranspose3d(channels, filters, 2, stride=2))
            self.add_module(f"dec{level}_up", up)
            # the upsampled features and the skip connection, concatenated
            self.add_module(f"dec{level}", ConvBlock(2 * filters, filters, **block))
            channels = filters
            coarse_channels[level] = filters
        self.logits = _glorot(nn.Conv3d(channels, n_classes, 1))
        if self.deep_supervision:
            for level in range(1, depth):
                self.add_module(f"ds{level}_logits",
                                _glorot(nn.Conv3d(coarse_channels[level], n_classes, 1)))

    def forward_all(self, x: torch.Tensor, spacing: torch.Tensor | None = None) -> list[torch.Tensor]:
        """Logits of every output: full resolution first, then ``ds1`` ... with deep supervision."""
        return self._outputs(x, spacing, heads=True)

    def forward(self, x: torch.Tensor, spacing: torch.Tensor | None = None) -> torch.Tensor:
        """Full-resolution class logits, (batch, n_classes, x, y, z)."""
        return self._outputs(x, spacing, heads=False)[0]

    def _outputs(self, x, spacing, heads):
        step = 2 ** (self.depth - 1)
        if any(n % step for n in x.shape[2:]):
            raise ValueError(f"input sides {tuple(x.shape[2:])} must be divisible by {step}")
        if self.conditioned and spacing is None:
            raise ValueError("this model is conditioned on spacing: pass spacing")
        emb = self.spacing_embedding(spacing) if self.conditioned else None
        skips = []
        for level in range(self.depth - 1):
            x = self.get_submodule(f"enc{level}")(x, emb)
            skips.append(x)
            x = F.max_pool3d(x, 2)
        x = self.bottom(x, emb)
        if self.bottom_strip is not None:
            x = self.bottom_strip(x)
        if self.bottom_dropout is not None:
            x = self.bottom_dropout(x)
        coarse = {self.depth - 1: x}
        for level in reversed(range(self.depth - 1)):
            x = self.get_submodule(f"dec{level}_up")(x)
            x = torch.cat([x, skips[level]], dim=1)
            x = self.get_submodule(f"dec{level}")(x, emb)
            coarse[level] = x
        outputs = [self.logits(x)]
        if heads and self.deep_supervision:
            outputs += [self.get_submodule(f"ds{level}_logits")(coarse[level])
                        for level in range(1, self.depth)]
        return outputs
