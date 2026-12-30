"""The crop sampler (sampler.py), on small volumes."""

import numpy as np
import pytest
import torch

from deepvoid.split import AXIS_ORDERS, make_split, slab_split

from deepvoid_torch.sampler import CropSampler, symmetry

N = 32


def _labels(seed=0):
    return np.random.default_rng(seed).integers(0, 4, (N, N, N)).astype(np.uint8)


def test_symmetry_matches_channels_last_turn():
    """The same turn as deepvoid.pipeline._symmetry, which works channels-last."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((2, 4, 5, 6, 3)).astype(np.float32)      # (batch, x, y, z, channels)
    for p in range(6):
        for flips in [(0, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]:
            ref = np.transpose(a, [0] + [1 + i for i in AXIS_ORDERS[p]] + [4])
            ref = np.flip(ref, [1 + i for i in range(3) if flips[i]])
            got = symmetry(torch.from_numpy(a).permute(0, 4, 1, 2, 3), p, flips)
            assert np.array_equal(got.permute(0, 2, 3, 4, 1).numpy(), ref)


def test_crops_stay_in_the_slab_and_match_their_labels():
    labels = _labels()
    region = slab_split(N, buffer=2)["train"]
    # The input is the label itself, so a crop and its labels must agree after any turn.
    s = CropSampler([labels.astype(np.float32)], [labels], region, crop=8, batch_size=4,
                    steps_per_epoch=10, seed=3, data_device="cpu", device="cpu")
    for step in range(20):
        b = s.batch_at(step)
        assert b.x.shape == (4, 1, 8, 8, 8) and b.y.shape == (4, 8, 8, 8)
        assert torch.equal(b.x[:, 0].long(), b.y)
        o = s.draws(step)["origins"]
        assert (o[:, 0] >= region.start).all() and (o[:, 0] + 8 <= region.stop).all()
        assert (o >= 0).all() and (o + 8 <= N).all()


def test_batches_depend_only_on_seed_and_step():
    labels = _labels()
    region = slab_split(N, buffer=2)["train"]
    make = lambda seed: CropSampler([labels.astype(np.float32)], [labels], region, crop=8, batch_size=4,
                                    seed=seed, data_device="cpu", device="cpu")
    a, b = make(1), make(1)
    assert torch.equal(a.batch_at(7).x, b.batch_at(7).x)
    assert not torch.equal(a.batch_at(7).x, a.batch_at(8).x)
    assert not torch.equal(a.batch_at(7).x, make(2).batch_at(7).x)
    a.set_epoch(2)
    assert torch.equal(a[3].x, b.batch_at(2 * len(b) + 3).x)


def test_all_48_symmetries_and_z_kept_with_rotate_z():
    labels = _labels()
    region = slab_split(N, buffer=2)["train"]
    s = CropSampler([labels.astype(np.float32)], [labels], region, crop=8, data_device="cpu", device="cpu")
    assert len({s.draws(i)["turn"] for i in range(2000)}) == 48
    # rotate "z": the z coordinate of every voxel stays on the last axis
    z = np.broadcast_to(np.arange(N, dtype=np.float32), (N, N, N)).copy()
    s = CropSampler([z], [labels], region, crop=8, rotate="z", data_device="cpu", device="cpu")
    turns = {s.draws(i)["turn"][0] for i in range(200)}
    assert turns == {0, 5}
    for step in range(30):
        x = s.batch_at(step).x[:, 0]
        diff = x[..., 1:] - x[..., :-1]                   # z changes along the last axis only
        assert torch.all(diff.abs() == 1)
        assert torch.all(x[:, 1:] == x[:, :-1]) and torch.all(x[:, :, 1:] == x[:, :, :-1])


def test_mixing_inputs_spacings_and_curriculum():
    labels = _labels()
    region = slab_split(N, buffer=2)["train"]
    inputs = [np.full((N, N, N), v, np.float32) for v in (0.0, 1.0, 2.0)]
    s = CropSampler(inputs, [labels] * 3, region, crop=8, batch_size=8, steps_per_epoch=50,
                    spacings=[3.0, 5.0, 10.0], curriculum={"start": [8, 1, 1], "end": [1, 1, 1], "epochs": 10},
                    data_device="cpu", device="cpu")
    first = np.concatenate([s.draws(i)["which"] for i in range(50)])           # epoch 0
    assert abs(np.mean(first == 0) - 0.8) < 0.06
    later = np.concatenate([s.draws(10 * 50 + i)["which"] for i in range(50)])  # epoch 10: equal
    assert abs(np.mean(later == 0) - 1 / 3) < 0.06
    b = s.batch_at(0)
    which = s.draws(0)["which"]
    assert torch.equal(b.spacing, torch.tensor([3.0, 5.0, 10.0])[which])
    assert torch.equal(b.x[:, 0, 0, 0, 0], torch.tensor(which, dtype=torch.float32))


def test_thin_wall_weights():
    from deepvoid.thin import thin_structure
    labels = _labels()
    region = slab_split(N, buffer=2)["train"]
    tags = thin_structure(labels, 2, (1, 2)).astype(np.float32)
    s = CropSampler([tags], [labels], region, crop=8, data_device="cpu", device="cpu",
                    thin_wall={"weight": 3.0, "thickness_cells": 2, "classes": [1, 2]})
    for step in range(10):
        b = s.batch_at(step)
        assert torch.equal(b.weight, 1.0 + 2.0 * b.x[:, 0])


def test_refuses_wedges():
    region = make_split(N, {"method": "wedges", "layout": "middle", "fractions": [0.7, 0.15, 0.15],
                                "buffer": 2})["train"]
    with pytest.raises(NotImplementedError):
        CropSampler([_labels().astype(np.float32)], [_labels()], region, crop=8, data_device="cpu", device="cpu")
