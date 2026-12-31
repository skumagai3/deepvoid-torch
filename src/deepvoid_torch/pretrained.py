"""Trained DeepVoid models in PyTorch, ready to predict, as ``deepvoid.pretrained``.

    from deepvoid_torch import pretrained

    model = pretrained.load()                         # download and convert once, then cached
    scores = model.predict(field, box_size=205.0, spacing=10.0)
    classes = scores.argmax(-1)                       # 0 void, 1 wall, 2 filament, 3 halo

Everything but the network is ``deepvoid.pretrained.Pretrained``'s: how the
inputs are built and scaled, the checks on cell size and spacing, and the
prediction in overlapping crops. A package folder holds ``model.json`` and
the network as ``model.pt``. The published models are Keras files, so
:func:`load` downloads the Keras package and converts it to ``model.pt``
once, which needs Keras 3 (``pip install "deepvoid-torch[convert] @ ..."``);
afterwards only PyTorch is needed.
"""

from __future__ import annotations

from pathlib import Path

from deepvoid import pretrained as keras_pretrained
from deepvoid.pretrained import DEFAULT, describe_run

from .predict import TorchModel, load_model


class Pretrained(keras_pretrained.Pretrained):
    """A trained PyTorch network and the recipe for its inputs.

    Predicts in float32 by default; ``half=True`` (set on the object)
    predicts in float16 on a GPU.
    """

    half: bool = False

    @classmethod
    def from_run(cls, run_folder: str | Path, catalog=None,
                 inputs: list[str] | None = None) -> "Pretrained":
        """A PyTorch training run folder, read as if it were a package."""
        from .runs import Run
        run = Run(run_folder, catalog)
        info = describe_run(run, inputs)
        info["weights"] = "best.pt"
        model = cls(Path(run_folder), info)
        model.half = bool(run.config["training"]["mixed_precision"])
        return model

    @property
    def model(self) -> TorchModel:
        if self._model is None:
            self._model = TorchModel(load_model(self.folder / self.info.get("weights", "model.pt")),
                                     half=self.half)
        return self._model


def load(name: str = DEFAULT, folder: str | Path = "deepvoid_models") -> Pretrained:
    """Download a published model into ``folder`` (once), convert it (once), and open it."""
    keras_package = keras_pretrained.load(name, folder)
    target = keras_package.folder
    if not (target / "model.pt").exists():
        from .convert import convert
        print("converting model.keras to model.pt (once) ...", flush=True)
        try:
            convert(target / "model.keras", target / "model.pt")
        except ImportError as err:
            raise ImportError("converting the published Keras model needs Keras 3: "
                              'pip install "deepvoid-torch[convert] @ '
                              'git+https://github.com/skumagai3/deepvoid-torch"') from err
    return Pretrained.from_folder(target)
