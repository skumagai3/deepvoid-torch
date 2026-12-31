# DeepVoid (PyTorch)

A PyTorch implementation of [DeepVoid](https://github.com/skumagai3/deepvoid),
a 3D U-Net that labels every cell of a simulated universe as void, wall,
filament or halo.

The original is written in TensorFlow/Keras. This repository reimplements
the parts that depend on the framework (the model, losses, crop sampler and
training loop) and imports everything else (data, T-web labels, splits,
scoring, figures) from `deepvoid`, so both versions label and score the same
way.

## Status

**This is very much a work in progress.** It can train and score runs on a
simulation box split into slabs or wedges, including radial redshift-space
views with line-of-sight channels and line-of-sight conditioning, from the
same configs as `deepvoid`, but no PyTorch run has been compared with a
Keras run yet. Not ported yet: survey masks, the distance and instance
heads, clDice, distillation, starting from another run (`init_from`), UNETR
and the subcube protocols. A config that asks for any of these is refused.
Use [deepvoid](https://github.com/skumagai3/deepvoid) for real work.

## What comes from `deepvoid`

`deepvoid` is installed as a dependency, pinned to one commit (see
`pyproject.toml`), so a change there cannot change results here until the
pin is moved. It brings NumPy (>=1.24), SciPy (>=1.10) and PyYAML (>=6),
but not TensorFlow, which is an optional extra of `deepvoid`.

The plan is to use these modules of `deepvoid` as they are. They need only
NumPy and SciPy (not all are imported here yet):

| module | contents |
|---|---|
| `catalog`, `data`, `io`, `volume`, `project` | the data catalog, downloading the published grids, reading and writing grids, project folders |
| `sources` (`tng`, `bolshoi`, `smdpl`, `quijote`, `indra`) | readers for each simulation |
| `grid`, `resample` | cloud-in-cell gridding of tracers, changing grid resolution |
| `labels` (`tweb`) | T-web labels |
| `observe` (`rsd`, `tracers`, `survey`) | redshift space, tracer selection, survey masks and selection |
| `inputs`, `preprocess` | building and normalizing model inputs |
| `config` | reading run configs and their defaults |
| `split`, `curriculum` | train/validation/test slabs, sampling across inputs |
| `run_setup` | a training run's data, split, normalization and targets |
| `scoring` | scoring a run's test region from a prediction function |
| `predict` | predicting a whole volume in overlapping crops |
| `evaluate`, `calibrate` | scores (MCC, F1, confusion matrices) and calibration of the class scores |
| `stopping` | early stopping |
| `figures`, `report`, `pointcloud` | figures, saving a notebook's figures and numbers, point clouds for Potree |

Used in part:

| module | used here | replaced here |
|---|---|---|
| `interpret` | the NumPy analysis functions | activations and input gradients |
| `pretrained`, `runs` | run folders, model packaging | loading saved models |

Rewritten in PyTorch: `models` (`unet`, `film`), `losses`, `pipeline` (the
crop sampler), `callbacks` and `train`. Not ported: `subcubes`, the first
paper's training protocol.

## Install

    pip install "deepvoid-torch @ git+https://github.com/skumagai3/deepvoid-torch"

## Training

    from deepvoid_torch.train import run
    out = run("configs/research/tng_dm_baseline.yaml")       # a deepvoid config

or `python -m deepvoid_torch.train CONFIG [--seeds 12 13 14]`. The run folder
has the same files as a Keras run's, with `best.pt` and `last.pt` in place of
`best.keras` and `last.keras`; the scores are computed by `deepvoid`'s own
scoring code. `training.xla: true` compiles the model with `torch.compile`.
TensorBoard logs are written if `tensorboard` is installed.

## Predicting

    from deepvoid_torch import pretrained
    model = pretrained.load()          # the published model, downloaded and converted once
    scores = model.predict(field, box_size=205.0, spacing=10.0)   # (n, n, n, 4)

`pretrained.load` converts the published Keras file to `model.pt` the first
time, which needs Keras 3 (the `convert` extra below). A PyTorch run folder
works the same way as in `deepvoid`: `deepvoid_torch.runs.Run(folder).predict(name)`,
or `deepvoid_torch.pretrained.Pretrained.from_run(folder)`. Inputs are built,
scaled and checked by `deepvoid`'s own code.

## Converting a Keras model

    pip install "deepvoid-torch[convert] @ git+https://github.com/skumagai3/deepvoid-torch"
    python -m deepvoid_torch.convert model.keras model.pt

Reading the `.keras` file needs Keras 3 (on any backend; TensorFlow is not
required). The `.pt` file it writes needs only PyTorch. Models with layers
not ported yet (the distance and instance heads, UNETR) are refused.

## Checked against the published model

The published DeepVoid model
([doi:10.5281/zenodo.24261832](https://doi.org/10.5281/zenodo.24261832)),
converted to PyTorch, gives the published test-slab scores
(`notebooks/01_check_published_model.ipynb`, TNG300-3 subhalo grids from
[doi:10.5281/zenodo.24233069](https://doi.org/10.5281/zenodo.24233069),
L4 GPU). Four-class MCC on the test slab:

| mean tracer separation ($h^{-1}$ Mpc) | 3 | 5 | 7 | 10 |
|---|---|---|---|---|
| published (Keras) | 0.8851 | 0.8423 | 0.7807 | 0.6834 |
| Keras, rerun | 0.8851 | 0.8423 | 0.7807 | 0.6834 |
| PyTorch, float32 | 0.8851 | 0.8423 | 0.7807 | 0.6834 |
| PyTorch, float16 | 0.8851 | 0.8423 | 0.7807 | 0.6834 |
| same class as Keras, PyTorch float16 (test slab) | 99.994% | 99.994% | 99.995% | 99.994% |
| largest class-score difference from Keras, PyTorch float16 | 0.0039 | 0.0032 | 0.0031 | 0.0028 |

The Keras model was trained with mixed precision and computes in float16,
so the two frameworks agree to float16 rounding rather than exactly; the
PyTorch model run in float16 is the closer comparison. In float32 it
differs from Keras by at most 0.012 in a class score and gives the same
class on 99.98% or more of test-slab voxels.

## Matching the Keras version

PyTorch and Keras use different defaults in places, so some settings are
given explicitly to reproduce the Keras model:

| | Keras | PyTorch default | here |
|---|---|---|---|
| tensor layout | (batch, x, y, z, channels) | (batch, channels, x, y, z) | PyTorch's, transposed at the model's input and output |
| batch norm epsilon | 1e-3 | 1e-5 | 1e-3 |
| batch norm momentum | 0.99, weight on the old running value | 0.1, weight on the new batch value | 1 - 0.99 = 0.01 |
| Adam epsilon | 1e-7 | 1e-8 | 1e-7 |
| `clipnorm` | each weight's gradient clipped on its own | `clip_grad_norm_` clips all together | each on its own |
| float16 loss scale | starts at 2^15 | starts at 2^16 | 2^15 |
| convolution weights | Glorot (Xavier) uniform | Kaiming uniform | Glorot uniform |
| convolution biases | zeros | uniform | zeros |
| model output | softmax class scores | (no convention) | logits; the softmax is applied where scores are needed |

Batch norm also differs in how it stores the running variance: PyTorch uses
the unbiased batch variance (dividing by n - 1), Keras the biased one
(dividing by n). With millions of voxels per channel in a batch the
difference is negligible.

## License

MIT
