"""Image-quality checks used to flag unreadable uploads."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

QUALITY_IMAGE_SIZE = (128, 128)


def load_rgb_array(image_input: Union[str, Path, Image.Image]) -> np.ndarray:
    """Load an image as a resized RGB float32 array normalized to [0, 1]."""
    if isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")
    else:
        with Image.open(image_input) as opened:
            image = opened.convert("RGB")
    resized = image.resize(QUALITY_IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def image_quality(image_input: Union[str, Path, Image.Image]) -> dict[str, float]:
    """Measure sharpness and exposure for an uploaded image."""
    rgb = load_rgb_array(image_input)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    laplacian = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    horizontal_edges = np.diff(gray, axis=1)
    vertical_edges = np.diff(gray, axis=0)
    return {
        "sharpness": float(np.var(laplacian) * 1000.0),
        "edge_energy": float(
            (np.mean(np.abs(horizontal_edges)) + np.mean(np.abs(vertical_edges)))
            * 0.5
        ),
        "mean_brightness": float(np.mean(gray)),
    }
