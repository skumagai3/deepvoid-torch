"""Training batches cut from whole volumes, as ``deepvoid.pipeline.CropSampler``.

Nothing is pre-cut into patches. Every input volume is kept whole (on the
GPU when it fits), each batch's crops are drawn inside the training slab,
cut out, and the whole batch gets one of the 48 symmetries of a cube (or one
of the 16 that keep z along z, with ``rotate: z``).

With several inputs, each crop in a batch comes from its own randomly chosen
input, with probabilities from ``deepvoid.curriculum`` (equal by default), so
batch normalization sees every input in every batch, as in ``deepvoid``.

Randomness is stateless: the draws for global step ``s`` come from a NumPy
generator seeded with ``(seed, s)``, so a resumed run gets the batches it
would have had. The random numbers differ from TensorFlow's, so a PyTorch
run does not see the same crops as a Keras run with the same seed.

Ported so far: slabs and wedges (with shifted views), several inputs and the
curriculum, spacings for a conditioned model, line-of-sight channels,
thin-wall weights. Not yet: subcubes, teacher scores, distance and instance
targets.

Tensors are channels-first: x (batch, channels, c, c, c), labels (batch, c,
c, c).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from deepvoid.curriculum import input_probabilities
from deepvoid.geometry import observer_outside
from deepvoid.split import AXIS_ORDERS, Region

Z_KEEPING = (0, 5)     # indices of the two AXIS_ORDERS that leave z in place
AUTO_GPU_SHARE = 0.2   # "auto": data on the GPU if it takes at most this share of its memory


@dataclass
class Batch:
    """One batch: inputs, labels, and optionally spacings and voxel weights."""
    x: torch.Tensor                    # (batch, channels, c, c, c), float32
    y: torch.Tensor                    # (batch, c, c, c), int64
    spacing: torch.Tensor | None       # (batch,), float32
    weight: torch.Tensor | None        # (batch, c, c, c), float32


def resolve_data_device(choice: str, stack_bytes: int, compute: torch.device) -> torch.device:
    """Where the stacked inputs and labels are kept, as ``deepvoid.pipeline.resolve_data_device``."""
    if choice not in ("auto", "gpu", "cpu"):
        raise ValueError("data_device must be 'auto', 'gpu' or 'cpu'")
    if compute.type == "cpu" or choice == "cpu":
        return torch.device("cpu")
    if choice == "gpu":
        return compute
    total = torch.cuda.get_device_properties(compute).total_memory
    if stack_bytes <= AUTO_GPU_SHARE * total:
        return compute
    print(f"training data ({stack_bytes / 2 ** 30:.1f} GiB) kept in ordinary memory: more than "
          f"{AUTO_GPU_SHARE:.0%} of the GPU's {total / 2 ** 30:.1f} GiB")
    return torch.device("cpu")


def symmetry(batch: torch.Tensor, p: int, flips) -> torch.Tensor:
    """Permute the grid axes by ``AXIS_ORDERS[p]``, then reverse the axes flagged in ``flips``.

    ``batch`` has its three grid axes last: (batch, x, y, z) or (batch,
    channels, x, y, z). The same turn as ``deepvoid.pipeline._symmetry``,
    which works on (batch, x, y, z, ...).
    """
    lead = batch.ndim - 3
    order = list(range(lead)) + [lead + a for a in AXIS_ORDERS[p]]
    batch = batch.permute(order)
    axes = [lead + a for a in range(3) if flips[a]]
    return batch.flip(axes) if axes else batch


def turn_vectors(batch: torch.Tensor, p: int, flips, first: int) -> torch.Tensor:
    """Turn the 3-vector channels ``first:first + 3`` of (batch, channels, x, y, z) with the crop.

    :func:`symmetry` moved old axis ``AXIS_ORDERS[p][i]`` to axis i and then
    reversed the flagged axes; a vector's components follow: component i
    becomes old component ``AXIS_ORDERS[p][i]``, negated where axis i was
    reversed (``deepvoid.pipeline._turn_vectors``).
    """
    vec = batch[:, first:first + 3][:, list(AXIS_ORDERS[p])]
    sign = torch.tensor([1.0 - 2.0 * f for f in flips], dtype=vec.dtype, device=vec.device)
    vec = vec * sign.view(1, 3, 1, 1, 1)
    return torch.cat([batch[:, :first], vec, batch[:, first + 3:]], dim=1)


def line_of_sight(origins: torch.Tensor, crop: int, cell: float, box: float, observer: torch.Tensor,
                  r_mean: float, r_std: float, distance: bool = True) -> torch.Tensor:
    """(batch, 4, c, c, c): unit vector from the observer and standardized distance.

    The same values as ``deepvoid.geometry.line_of_sight_channels`` (grid
    point i at i * cell, positions modulo the box measured from the
    observer), computed in float32 where the crops are, as
    ``deepvoid.pipeline._line_of_sight``. Three channels without the distance.
    """
    offsets = torch.arange(crop, device=origins.device)
    idx = (origins[:, :, None] + offsets).float() * cell                 # (batch, 3, c)
    rel = torch.remainder(idx - observer.view(1, 3, 1), box)
    x = rel[:, 0, :, None, None]
    y = rel[:, 1, None, :, None]
    z = rel[:, 2, None, None, :]
    x, y, z = torch.broadcast_tensors(x, y, z)
    r = torch.sqrt(x * x + y * y + z * z)
    inv = torch.where(r > 0, 1.0 / r.clamp(min=1e-30), torch.zeros_like(r))
    parts = [x * inv, y * inv, z * inv] + ([(r - r_mean) / r_std] if distance else [])
    return torch.stack(parts, dim=1)


class CropSampler:
    """Random crops from whole volumes; see the module docstring.

    ``inputs``: one normalized input array per volume, (n, n, n) or (n, n, n,
    channels) as ``deepvoid.inputs.build`` makes them. ``labels``: one label
    array per input; inputs may share one. ``region``: the slab or wedge
    crops are drawn from (``deepvoid.split``); crops never leave it or cross
    the box faces. ``shifts``: with a wedge, each input's ``grid_shift_cells``
    (catalog): a shifted view's wedge is rolled with its labels. ``spacings``:
    each input's tracer spacing, for a conditioned model.
    ``line_of_sight``: the run's saved line-of-sight settings (``{"n",
    "box_size", "observer", "r_mean", "r_std", "distance"}``); four channels
    are appended to every crop (three without the distance), and turned with
    it so the unit vector still points along the crop's own lines of sight. ``thin_wall``: ``{"weight", "thickness_cells", "classes"}``; voxel
    weights are ``weight`` at thin voxels (``deepvoid.thin.thin_structure``,
    computed once on each whole label array) and 1 elsewhere.
    """

    def __init__(self, inputs: list[np.ndarray], labels: list[np.ndarray], region: Region,
                 crop: int = 96, batch_size: int = 8, steps_per_epoch: int = 200,
                 rotate=True, seed: int = 0, spacings: list[float] | None = None,
                 curriculum: dict | None = None, thin_wall: dict | None = None,
                 line_of_sight: dict | None = None, shifts: list | None = None,
                 data_device: str = "auto", device: torch.device | str | None = None):
        if not isinstance(region, Region) and not hasattr(region, "crop_origin_table"):
            raise NotImplementedError(f"{type(region).__name__} regions are not ported to PyTorch yet")
        if len(inputs) != len(labels):
            raise ValueError("need one label array per input array")
        if spacings is not None and len(spacings) != len(inputs):
            raise ValueError("need one spacing per input array")
        if rotate not in (True, False, "z"):
            raise ValueError("rotate must be True, False or 'z'")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.crop, self.batch_size, self.steps = crop, batch_size, steps_per_epoch
        self.rotate, self.seed, self.curriculum = rotate, seed, curriculum
        self.n_inputs = len(inputs)
        self.spacings = None if spacings is None else torch.tensor(spacings, dtype=torch.float32)
        n = np.shape(inputs[0])[0]
        self.origins = self.tables = None
        if isinstance(region, Region):
            self.origins = region.crop_origins(crop, n)        # one range per axis
        else:
            # A wedge: (x, y) origins where the crop fits and z origins, per input
            # (a shifted view's wedge is rolled with its labels).
            shifts = shifts or [(0, 0, 0)] * len(inputs)
            if len(shifts) != len(inputs):
                raise ValueError("need one shift per input array")
            self.tables = [(region.crop_origin_table(crop, n, tuple(sh)),
                            region.z_origins(crop, n, int(sh[2])) if hasattr(region, "z_origins")
                            else np.arange(n - crop + 1)) for sh in shifts]
        self.n_density = _channels_first(np.asarray(inputs[0][:1, :1, :1])).shape[0]
        self.los = None
        if line_of_sight is not None:
            los = dict(line_of_sight)
            if int(los["n"]) != n:
                raise ValueError(f"line_of_sight n ({los['n']}) differs from the input grid ({n})")
            if observer_outside(los.get("observer", (0, 0, 0)), float(los["box_size"])):
                raise ValueError("an observer outside the box is for scoring only: the training "
                                 "crops' line-of-sight channels wrap positions around the box")
            self.los = {"cell": float(los["box_size"]) / n, "box": float(los["box_size"]),
                        "observer": torch.tensor(np.asarray(los.get("observer", (0, 0, 0)), np.float32)),
                        "r_mean": float(los["r_mean"]), "r_std": float(los["r_std"]),
                        "distance": bool(los.get("distance", True))}

        # Inputs often share one label array: each distinct array is stacked once.
        label_ids = list(dict.fromkeys(id(a) for a in labels))
        by_id = {id(a): a for a in labels}
        self.label_of = [label_ids.index(id(a)) for a in labels]
        self.thin_weight = self.thin_share = None
        tags = None
        if thin_wall is not None:
            from deepvoid.thin import thin_structure
            tags = [thin_structure(np.asarray(by_id[i]), thin_wall["thickness_cells"],
                                   thin_wall["classes"]) for i in label_ids]
            first = np.asarray(by_id[label_ids[0]])
            self.thin_share = {int(c): float(tags[0][first == c].mean()) if (first == c).any()
                               else float("nan") for c in thin_wall["classes"]}
            self.thin_weight = float(thin_wall["weight"])

        # float16 inputs (channels first), uint8 labels and thin-structure tags
        stack_bytes = (sum(int(np.prod(np.shape(a))) * 2 for a in inputs)
                       + len(label_ids) * int(np.prod(np.shape(labels[0]))) * (2 if tags else 1))
        self.data_device = resolve_data_device(data_device, stack_bytes, self.device)
        self.x = torch.from_numpy(np.stack([_channels_first(np.asarray(a, np.float16))
                                            for a in inputs])).to(self.data_device)
        self.y = torch.from_numpy(np.stack([np.asarray(by_id[i], np.uint8)
                                            for i in label_ids])).to(self.data_device)
        self.tags = (None if tags is None else
                     torch.from_numpy(np.stack(tags).astype(np.uint8)).to(self.data_device))
        self.epoch = 0

    def __len__(self) -> int:
        return self.steps

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def draws(self, step: int) -> dict:
        """The random choices for global step ``step``: inputs, origins and the turn."""
        rng = np.random.default_rng([self.seed, step])
        p = input_probabilities(self.curriculum, self.n_inputs, step // self.steps)
        which = rng.choice(self.n_inputs, size=self.batch_size, p=p)
        u = rng.random((self.batch_size, 3))
        if self.origins is not None:                    # a slab: three ranges
            origins = np.stack([[r.start + int(a * len(r)) for r, a in zip(self.origins, row)]
                                for row in u])
        else:                                           # a wedge: a table row and a z origin
            rows = []
            for v, row in zip(which, u):
                xy, z = self.tables[v]
                rows.append([*xy[min(int(row[0] * len(xy)), len(xy) - 1)],
                             z[min(int(row[2] * len(z)), len(z) - 1)]])
            origins = np.array(rows, dtype=np.int64)
        turn = None
        if self.rotate:
            perm = int(rng.choice(Z_KEEPING)) if self.rotate == "z" else int(rng.integers(6))
            turn = (perm, tuple(int(f) for f in rng.integers(0, 2, 3)))
        return {"which": which, "origins": origins, "turn": turn}

    def batch_at(self, step: int) -> Batch:
        """The batch of global training step ``step`` (epoch * steps per epoch + index)."""
        d = self.draws(step)
        c = self.crop
        xs, ys, ts = [], [], []
        for v, (i, j, k) in zip(d["which"], d["origins"]):
            xs.append(self.x[v, :, i:i + c, j:j + c, k:k + c])
            label = self.label_of[v]
            ys.append(self.y[label, i:i + c, j:j + c, k:k + c])
            if self.tags is not None:
                ts.append(self.tags[label, i:i + c, j:j + c, k:k + c])
        x = torch.stack(xs).to(self.device, non_blocking=True)
        y = torch.stack(ys).to(self.device, non_blocking=True)
        t = torch.stack(ts).to(self.device, non_blocking=True) if ts else None
        x = x.float()
        if self.los is not None:
            g = line_of_sight(torch.from_numpy(d["origins"]).to(self.device), c, self.los["cell"],
                              self.los["box"], self.los["observer"].to(self.device),
                              self.los["r_mean"], self.los["r_std"], self.los["distance"])
            x = torch.cat([x, g], dim=1)
        if d["turn"] is not None:
            x, y = symmetry(x, *d["turn"]), symmetry(y, *d["turn"])
            t = symmetry(t, *d["turn"]) if t is not None else None
            if self.los is not None:
                x = turn_vectors(x, *d["turn"], self.n_density)
        weight = None if t is None else 1.0 + (self.thin_weight - 1.0) * t.float()
        spacing = (None if self.spacings is None else
                   self.spacings[torch.from_numpy(d["which"])].to(self.device))
        return Batch(x, y.long(), spacing, weight)

    def __getitem__(self, index: int) -> Batch:
        return self.batch_at(self.epoch * self.steps + index)

    def batches(self, first_step: int, last_step: int):
        """Batches for global steps ``first_step`` to ``last_step - 1``, in order."""
        for step in range(first_step, last_step):
            yield self.batch_at(step)


def _channels_first(a: np.ndarray) -> np.ndarray:
    """(n, n, n) or (n, n, n, channels) -> (channels, n, n, n)."""
    return a[None] if a.ndim == 3 else np.moveaxis(a, -1, 0)
