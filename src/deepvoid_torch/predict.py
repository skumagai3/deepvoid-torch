"""Loading a saved PyTorch model and predicting with it.

A saved model (``best.pt`` in a run folder, or a converted ``model.pt``) is a
dict with the ``UNet3D`` arguments under ``"architecture"`` and the weights
under ``"state_dict"``.

``deepvoid``'s prediction and scoring code (``predict.predict_volume``,
``scoring.evaluate_box``) works on NumPy arrays in the Keras layout,
(batch, x, y, z, channels), and expects softmax class scores back.
:func:`predict_fn` wraps a PyTorch model to do that.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .models import UNet3D


def load_model(path: str | Path, device: torch.device | str | None = None) -> UNet3D:
    """A saved model, on ``device`` (the GPU if there is one), in evaluation mode."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    saved = torch.load(path, map_location=device, weights_only=True)
    model = UNet3D(**saved["architecture"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()


def save_model(model: UNet3D, architecture: dict, path: str | Path) -> None:
    """Save the architecture and weights, written to a temporary file first and then renamed."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"architecture": architecture, "state_dict": model.state_dict()}, tmp)
    tmp.replace(path)


class TorchModel:
    """A PyTorch model with Keras's ``predict_on_batch``, for code written for Keras models.

    ``predict_on_batch`` takes a NumPy batch in the Keras layout, or for a
    model conditioned on spacing the dict ``{"density": batch, "spacing": s}``
    with s of shape (batch, 1, 1, 1, 1), and returns softmax class scores in
    the Keras layout. ``deepvoid``'s ``Pretrained.predict`` calls nothing else.
    """

    def __init__(self, model: UNet3D, half: bool = False):
        self.module, self._predict = model, predict_fn(model, half)

    def predict_on_batch(self, batch):
        if isinstance(batch, dict):
            s = np.asarray(batch["spacing"]).reshape(-1)
            if not np.all(s == s[0]):
                raise ValueError("one spacing per batch is supported")
            return self._predict(batch["density"], float(s[0]))
        return self._predict(batch)


def predict_fn(model: torch.nn.Module, half: bool = False):
    """``predict(batch, spacing)`` for ``deepvoid.scoring.evaluate_box``.

    ``batch``: NumPy (batch, c, c, c, channels); ``spacing``: None, or the
    tracer spacing for a model conditioned on it. Returns the softmax class
    scores, (batch, c, c, c, classes), float32. ``half``: compute in float16
    (autocast, on a GPU), as a run trained with mixed precision does.
    """
    device = next(model.parameters()).device

    @torch.no_grad()
    def predict(batch: np.ndarray, spacing: float | None = None) -> np.ndarray:
        model.eval()
        x = torch.from_numpy(np.ascontiguousarray(batch, np.float32)).to(device).permute(0, 4, 1, 2, 3)
        s = None if spacing is None else torch.full((len(batch),), float(spacing), device=device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=half and device.type == "cuda"):
            logits = model(x, s)
        return torch.softmax(logits.float(), dim=1).permute(0, 2, 3, 4, 1).cpu().numpy()
    return predict
