"""A PyTorch run folder, for looking at results, as ``deepvoid.runs``.

    from deepvoid_torch.runs import Run

    run = Run("/content/drive/MyDrive/deepvoid_runs/<name>")
    run.log["val_void_mcc"]                       # as for a Keras run
    scores = run.predict("tng300-3/subhalos/L10")   # (n, n, n, 4) class scores

Everything but the model is ``deepvoid.runs.Run``'s: the config, split,
log, scores and inputs are read the same way for runs of both frameworks.
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np

from deepvoid.inputs import smoothing_edges
from deepvoid.predict import predict_volume
from deepvoid.run_setup import _extra_channels
from deepvoid.runs import Run as KerasRun

from .predict import TorchModel, load_model


class Run(KerasRun):
    @cached_property
    def model(self) -> TorchModel:
        """``best.pt``, predicting in float16 if the run trained with mixed precision."""
        half = bool(self.config["training"]["mixed_precision"])
        return TorchModel(load_model(self.path / "best.pt"), half=half)

    @property
    def distance_model(self):
        raise NotImplementedError("distance outputs are not ported to PyTorch yet")

    @property
    def instance_model(self):
        raise NotImplementedError("instance outputs are not ported to PyTorch yet")

    def predict(self, name: str | None = None, output: str = "classes", **evaluate) -> np.ndarray:
        """Class scores (n, n, n, 4) for a whole box, as in evaluation.

        Line-of-sight channels, if the run has them, come from its saved
        observer and distance statistics. ``evaluate`` overrides the run's evaluate settings (crop, margin,
        batch_size, tta, out_dtype). Only ``output="classes"`` is ported.
        """
        if output != "classes":
            raise NotImplementedError(f"output {output!r} is not ported to PyTorch yet")
        norms = json.loads((self.path / "normalization.json").read_text())
        los = norms.get("#line_of_sight")
        los = los if los is not None and los.get("channels", True) else None
        out_dtype = evaluate.pop("out_dtype", np.float32)
        ev = {**self.config["evaluate"], **evaluate}
        name = name or self.config["data"]["inputs"][0]
        model = self.model
        if model.module.conditioned:
            spacing = float(self.catalog.info(name)["spacing"])

            def fn(b):
                return model.predict_on_batch({"density": b, "spacing": np.full(len(b), spacing)})
        else:
            fn = model.predict_on_batch
        return predict_volume(fn, self.input(name), crop=ev["crop"], margin=ev["margin"],
                              batch_size=ev["batch_size"], tta=ev["tta"], out_dtype=out_dtype,
                              extra_channels=_extra_channels(los),
                              periodic=smoothing_edges(self.catalog.info(name)) == "wrap")


def find_runs(root: str | Path, catalog=None) -> list[Run]:
    """PyTorch run folders (holding ``best.pt``) under ``root``, sorted by name."""
    return [Run(p.parent, catalog) for p in sorted(Path(root).glob("*/best.pt"))]
