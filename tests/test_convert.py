"""The converted model must give the Keras model's outputs.

Needs Keras 3; it is run on its PyTorch backend, so TensorFlow is not
required. Skipped if Keras is not installed.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np
import pytest
import torch

keras = pytest.importorskip("keras")
unet3d = pytest.importorskip("deepvoid.models.unet").unet3d

from deepvoid_torch.convert import architecture, convert, from_keras

# One case per option, and one with several together.
OPTIONS = {
    "plain": dict(depth=3, in_channels=2),
    "depth 4, one channel": dict(depth=4, in_channels=1),
    "conditioned": dict(depth=3, in_channels=2, conditioning={"units": 8, "noise": 0.1}),
    "dropout": dict(depth=3, in_channels=2, dropout=0.2),
    "strip pooling": dict(depth=3, in_channels=2, strip_pool={"axes": ["x", "z"], "length": 3}),
    "deep supervision": dict(depth=3, in_channels=2, deep_supervision=True),
    "line-of-sight conditioning": dict(depth=3, in_channels=6, n_los=4,
                                       los_conditioning={"blocks": ["enc0", "enc1", "bottom", "dec1", "dec0"],
                                                         "units": 8}),
    "line-of-sight, some blocks, no distance": dict(depth=4, in_channels=5, n_los=3,
                                                    los_conditioning={"blocks": ["enc1", "bottom"],
                                                                      "units": 4}),
    "all": dict(depth=4, in_channels=2, conditioning={"units": 8}, dropout=0.1,
                strip_pool={"axes": ["z"], "length": 3}, deep_supervision=True),
}


def _randomize(keras_model, rng):
    """Random batch-norm statistics, and random values for every weight that starts at zero.

    Weights that start at zero (FiLM, the strip pooling's last convolution,
    biases) would otherwise hide a conversion mistake.
    """
    for layer in keras_model.layers:
        w = layer.get_weights()
        if not w:
            continue
        if type(layer).__name__ == "BatchNormalization":
            layer.set_weights([1 + 0.2 * rng.standard_normal(w[0].shape),
                               0.2 * rng.standard_normal(w[1].shape),
                               0.5 * rng.standard_normal(w[2].shape),
                               rng.uniform(0.5, 2.0, w[3].shape)])
        else:
            layer.set_weights([0.1 * rng.standard_normal(a.shape) if not a.any() else a for a in w])


def _keras_outputs(model, x, spacing):
    inputs = x if spacing is None else {"density": x, "spacing": np.full((len(x), 1, 1, 1, 1), spacing,
                                                                          np.float32)}
    out = model(inputs, training=False)
    out = out if isinstance(out, (list, tuple)) else [out]
    return [o.detach().cpu().numpy() for o in out]


def _torch_outputs(model, x, spacing):
    s = None if spacing is None else torch.full((len(x),), spacing)
    with torch.no_grad():
        logits = model.forward_all(torch.from_numpy(x).permute(0, 4, 1, 2, 3), s)
    return [torch.softmax(z, dim=1).permute(0, 2, 3, 4, 1).numpy() for z in logits]


@pytest.mark.parametrize("label", OPTIONS)
def test_same_outputs_as_keras(label):
    options = OPTIONS[label]
    keras.utils.set_random_seed(0)
    rng = np.random.default_rng(1)
    keras_model = unet3d(**options)
    _randomize(keras_model, rng)
    side = 4 * 2 ** (options["depth"] - 1)          # a bottleneck of 4 cells
    x = rng.standard_normal((2, side, side, side, options["in_channels"])).astype(np.float32)
    spacing = 7.0 if "conditioning" in options else None
    model = from_keras(keras_model)
    expected = _keras_outputs(keras_model, x, spacing)
    got = _torch_outputs(model, x, spacing)
    assert len(got) == len(expected)
    for e, g in zip(expected, got):
        assert e.shape == g.shape
        assert np.abs(e - g).max() < 1e-5
    n_keras = sum(int(np.prod(w.shape)) for w in keras_model.trainable_weights)
    assert sum(p.numel() for p in model.parameters()) == n_keras


def test_architecture_read_back():
    arch = architecture(unet3d(**OPTIONS["all"]))
    assert arch["depth"] == 4 and arch["in_channels"] == 2
    assert arch["conditioning"]["units"] == 8
    assert arch["dropout"] == 0.1 and arch["deep_supervision"]
    assert arch["strip_pool"] == {"axes": ["z"], "length": 3}


def test_convert_file(tmp_path):
    keras_model = unet3d(depth=3, in_channels=2)
    keras_model.save(tmp_path / "model.keras")
    convert(tmp_path / "model.keras", tmp_path / "model.pt")
    saved = torch.load(tmp_path / "model.pt")
    assert saved["architecture"]["depth"] == 3
    assert saved["architecture"]["in_channels"] == 2


def test_unported_options_refused():
    with pytest.raises(NotImplementedError):
        from_keras(unet3d(depth=3, distance_head=True))
    with pytest.raises(NotImplementedError):
        from_keras(unet3d(depth=3, instance_heads="flow"))


def test_line_of_sight_architecture_read_back():
    arch = architecture(unet3d(**OPTIONS["line-of-sight, some blocks, no distance"]))
    assert arch["los_conditioning"] == {"blocks": ["bottom", "enc1"], "units": 4}
    assert arch["n_los"] == 3
