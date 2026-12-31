"""Copy the weights of a Keras DeepVoid model into a PyTorch one.

    python -m deepvoid_torch.convert model.keras model.pt

Reading a ``.keras`` file needs Keras 3 (any backend; TensorFlow is not
required). The PyTorch model built from it, and the ``.pt`` file written,
need only PyTorch.

Each Keras layer is matched to the PyTorch module of the same name
(:func:`_torch_name`: ``enc0_conv1`` -> ``enc0.conv1``, ``bottom_strip_z_conv``
-> ``bottom_strip.conv_z``; ``dec0_up``, ``logits`` and ``ds1_logits`` keep
their names). Keras stores convolution
kernels as (kx, ky, kz, in, out) and transposed-convolution kernels as
(kx, ky, kz, out, in); PyTorch stores them as (out, in, kx, ky, kz) and
(in, out, kx, ky, kz). In both cases the same reordering of axes,
(4, 3, 0, 1, 2), takes one to the other. Batch norm's four arrays map
directly: gamma, beta, moving mean, moving variance -> weight, bias,
running_mean, running_var. Dense layers (the spacing embedding and FiLM)
store their kernel as (in, out), PyTorch's Linear as (out, in): transposed.
Models with layers not ported yet (the distance and instance heads, UNETR)
are refused.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import torch

from .models import UNet3D

KERNEL_AXES = (4, 3, 0, 1, 2)      # Keras kernel axes in PyTorch order

# Keras layers of options deepvoid-torch can't build yet
NOT_PORTED = {"distance_conv": "the distance head", "flow_conv": "the flow head",
              "center_conv": "the instance heads", "offset_conv": "the instance heads"}


def architecture(keras_model) -> dict:
    """The ``UNet3D`` arguments that rebuild a Keras ``unet3d`` model."""
    names = {layer.name for layer in keras_model.layers}
    missing = sorted({what for name, what in NOT_PORTED.items() if name in names})
    if missing:
        raise NotImplementedError(f"not ported to PyTorch yet: {', '.join(missing)}")
    if "enc0_conv1" not in names:
        raise NotImplementedError("only the U-Net (model.arch 'unet') is ported to PyTorch")
    enc0 = keras_model.get_layer("enc0_conv1").get_weights()[0]
    batch_norm = "enc0_bn1" in names
    arch = dict(
        depth=sum(f"enc{i}_conv1" in names for i in range(len(names))) + 1,
        base_filters=enc0.shape[-1],
        n_classes=keras_model.get_layer("logits").get_weights()[0].shape[-1],
        in_channels=enc0.shape[-2],
        batch_norm=batch_norm,
        bn_momentum=keras_model.get_layer("enc0_bn1").momentum if batch_norm else 0.99,
    )
    if "spacing_embedding" in names:
        c = keras_model.get_layer("spacing_embedding").get_config()
        arch["conditioning"] = {"units": c["units"], "noise": c["noise"], "seed": c["seed"]}
    if "los_embedding" in names:
        blocks = [b for b in ["bottom"] + [f"{p}{i}" for p in ("enc", "dec") for i in range(arch["depth"])]
                  if f"{b}_film1" in names]
        arch["los_conditioning"] = {"blocks": blocks,
                                    "units": keras_model.get_layer("los_embedding").get_config()["units"]}
        arch["n_los"] = int(keras_model.get_layer("los_channels").get_config()["count"])
    if "bottom_dropout" in names:
        arch["dropout"] = float(keras_model.get_layer("bottom_dropout").rate)
    if "ds1" in names:
        arch["deep_supervision"] = True
    axes = [a for a in "xyz" if f"bottom_strip_{a}_pool" in names]
    if axes:
        pool = keras_model.get_layer(f"bottom_strip_{axes[0]}_pool").pool_size
        arch["strip_pool"] = {"axes": axes, "length": int(pool["xyz".index(axes[0])])}
    return arch


def _torch_name(name: str) -> str:
    """The PyTorch module name of a Keras layer (``enc0_conv1`` -> ``enc0.conv1``)."""
    m = re.fullmatch(r"(enc\d+|bottom|dec\d+)_(conv\d|bn\d|film\d)", name)
    if m:
        return f"{m[1]}.{m[2]}"
    m = re.fullmatch(r"bottom_strip_([xyz])_conv", name)
    if m:
        return f"bottom_strip.conv_{m[1]}"
    if name == "bottom_strip_out":
        return "bottom_strip.out"
    return name               # dec{l}_up, logits, ds{l}_logits, spacing_embedding, los_embedding


def state_dict(keras_model) -> dict[str, torch.Tensor]:
    """PyTorch weights, keyed by parameter name, from a Keras ``unet3d`` model."""
    out = {}
    for layer in keras_model.layers:
        weights = layer.get_weights()
        if not weights:
            continue
        name, kind = _torch_name(layer.name), type(layer).__name__
        if kind in ("Conv3D", "Conv3DTranspose"):
            out[f"{name}.weight"] = np.transpose(weights[0], KERNEL_AXES)
            if len(weights) == 2:
                out[f"{name}.bias"] = weights[1]
        elif kind == "BatchNormalization":
            for key, w in zip(("weight", "bias", "running_mean", "running_var"), weights):
                out[f"{name}.{key}"] = w
        elif kind == "FiLM":
            # Dense kernel (units, 2 * channels) -> Linear weight (2 * channels, units)
            kernel, bias = layer.proj.get_weights()
            out[f"{name}.proj.weight"], out[f"{name}.proj.bias"] = kernel.T, bias
        elif kind in ("SpacingEmbedding", "LineOfSightEmbedding"):
            for dense in ("dense1", "dense2"):
                kernel, bias = getattr(layer, dense).get_weights()
                out[f"{name}.{dense}.weight"], out[f"{name}.{dense}.bias"] = kernel.T, bias
        else:
            raise NotImplementedError(f"no conversion for layer {layer.name} ({kind})")
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}


def from_keras(keras_model) -> UNet3D:
    """A PyTorch ``UNet3D`` holding the weights of a Keras ``unet3d`` model.

    Every PyTorch parameter and batch-norm statistic must be filled, and
    every Keras weight used; anything else is an error.
    """
    model = UNet3D(**architecture(keras_model))
    weights = state_dict(keras_model)
    expected = {k for k in model.state_dict() if not k.endswith("num_batches_tracked")}
    missing, extra = expected - set(weights), set(weights) - expected
    if missing or extra:
        raise ValueError(f"weights do not match: missing {sorted(missing)}, "
                         f"unused {sorted(extra)}")
    # num_batches_tracked has no Keras counterpart; it is only used when
    # momentum is None, which it never is here, so it keeps its value of 0.
    model.load_state_dict(weights, strict=False)
    return model.eval()


def convert(keras_path, out_path) -> UNet3D:
    """Read a ``.keras`` file and save the PyTorch model's architecture and weights."""
    import keras
    keras_model = keras.models.load_model(keras_path, compile=False)
    model = from_keras(keras_model)
    torch.save({"architecture": architecture(keras_model),
                "state_dict": model.state_dict()}, out_path)
    return model


def main():
    parser = argparse.ArgumentParser(description="Convert a Keras DeepVoid model to PyTorch.")
    parser.add_argument("keras_path")
    parser.add_argument("out_path")
    args = parser.parse_args()
    convert(args.keras_path, args.out_path)
    print(f"wrote {args.out_path}")


if __name__ == "__main__":
    main()
