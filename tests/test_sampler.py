"""The crop sampler (sampler.py), on small volumes."""

import numpy as np
import pytest
import torch

from deepvoid.split import AXIS_ORDERS, make_split, slab_split

from deepvoid_torch.sampler import CropSampler, line_of_sight, symmetry, turn_vectors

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


WEDGES = {"method": "wedges", "layout": "middle", "fractions": [0.66, 0.17, 0.17], "buffer": 0}


def test_wedge_crops_stay_inside_their_wedge_with_shifted_views():
    labels = _labels()
    region = make_split(N, WEDGES)["train"]
    shift = (0, 16, 16)
    pos = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing="ij"), axis=-1).astype(np.float32)
    s = CropSampler([pos, pos], [labels, labels], region, crop=8, batch_size=4, rotate=False,
                    shifts=[(0, 0, 0), shift], data_device="cpu", device="cpu")
    masks = [region.mask(N), region.mask(N, shift)]
    for step in range(30):
        d = s.draws(step)
        x = s.batch_at(step).x
        for b, (v, o) in enumerate(zip(d["which"], d["origins"])):
            assert (o >= 0).all() and (o + 8 <= N).all()                 # never crosses the box faces
            i, j, k = (x[b, a].long().numpy() for a in range(3))
            assert masks[v][i, j, k].all()                                # every voxel in the (rolled) wedge


def test_turn_vectors_matches_channels_last_turn():
    """The same vector turn as deepvoid.pipeline._turn_vectors, which works channels-last."""
    rng = np.random.default_rng(1)
    a = rng.standard_normal((2, 4, 4, 4, 5)).astype(np.float32)          # density, vector (3), distance
    for p in range(6):
        for flips in [(0, 0, 0), (1, 0, 1), (1, 1, 1)]:
            vec = a[..., 1:4][..., list(AXIS_ORDERS[p])] * (1 - 2 * np.array(flips, np.float32))
            ref = np.concatenate([a[..., :1], vec, a[..., 4:]], axis=-1)
            got = turn_vectors(torch.from_numpy(a).permute(0, 4, 1, 2, 3), p, flips, 1)
            assert np.allclose(got.permute(0, 2, 3, 4, 1).numpy(), ref)


def test_line_of_sight_channels_match_geometry():
    from deepvoid.geometry import line_of_sight_channels
    origins = torch.tensor([[0, 3, 20], [24, 0, 5]])
    for distance in (True, False):
        g = line_of_sight(origins, 8, 2.0, 64.0, torch.tensor([0.0, 0.0, 0.0]), 30.0, 10.0, distance)
        for b, o in enumerate(origins.numpy()):
            ref = line_of_sight_channels(*(np.arange(c, c + 8) for c in o), N, 64.0, 30.0, 10.0,
                                         (0, 0, 0), distance)
            assert np.allclose(g[b].permute(1, 2, 3, 0).numpy(), ref, atol=1e-5)


def test_line_of_sight_channels_turn_with_the_crop():
    """After any turn, the unit vector at each voxel still points from the observer to that voxel."""
    labels = _labels()
    region = make_split(N, WEDGES)["train"]
    cell, box = 2.0, 2.0 * N
    # Input: each voxel's position from the observer at the corner (h^-1 Mpc).
    pos = (np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing="ij"), axis=-1) * cell).astype(np.float32)
    los = {"n": N, "box_size": box, "observer": [0, 0, 0], "r_mean": 30.0, "r_std": 10.0}
    s = CropSampler([pos], [labels], region, crop=8, batch_size=4, line_of_sight=los,
                    data_device="cpu", device="cpu")
    for step in range(40):
        d, b = s.draws(step), s.batch_at(step)
        assert b.x.shape[1] == 3 + 4
        # The position channels are turned only as a grid; turn their components as a vector too.
        p = turn_vectors(b.x, *d["turn"], 0)[:, :3]
        unit = p / p.norm(dim=1, keepdim=True).clamp(min=1e-6)
        assert torch.allclose(b.x[:, 3:6], unit, atol=1e-5)
        assert torch.allclose(b.x[:, 6], (p.norm(dim=1) - 30.0) / 10.0, atol=1e-4)
