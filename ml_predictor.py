"""YOLO classification integration with explanations and uncertainty handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image
from ultralytics import YOLO

from config import DEFAULT_CONFIDENCE_THRESHOLD
from ml_model.features import image_quality
from ml_model.train import (
    CLASS_NAMES,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    IMAGE_SIZE,
)

CATEGORY_GUIDANCE = {
    "Healthy": {
        "explanation": "The flower image most closely matches the fresh, healthy RosePixels examples.",
        "recommendation": "No disease action needed. Continue routine crop monitoring.",
    },
    "Suspected infection": {
        "explanation": "Possible disease symptoms were detected; this category was not directly represented in the training labels.",
        "recommendation": "Inspect this plant closely under good light and monitor nearby blossoms.",
    },
    "Visible infection": {
        "explanation": "The flower image most closely matches the diseased RosePixels examples.",
        "recommendation": "Inspect the plant and nearby blossoms to confirm disease before taking action.",
    },
    "Natural ageing": {
        "explanation": "The flower image most closely matches the dry RosePixels examples.",
        "recommendation": "This may be normal flower ageing. Check for spreading spots or other symptoms.",
    },
    "Physical damage": {
        "explanation": "Physical damage was not directly represented in the training labels.",
        "recommendation": "Inspect the flower for mechanical or pest damage.",
    },
    "Uncertain": {
        "explanation": "Image sharpness, lighting, or class confidence was too low for a reliable prediction.",
        "recommendation": "Capture a clearer, well-lit close-up of the flower and submit again.",
    },
}


class FlowerPredictor:
    """Load a trained YOLO classification checkpoint and classify flower images."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metrics_path: Path = DEFAULT_METRICS_PATH,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        min_sharpness: float = 0.05,
        min_margin: float = 0.12,
    ) -> None:
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self.confidence_threshold = confidence_threshold
        self.min_sharpness = min_sharpness
        self.min_margin = min_margin

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. "
                "Train it with `python -m ml_model.train --dataset-zip <RosePixels.zip>`."
            )

        self.model = YOLO(str(self.model_path))
        self.metrics: dict = {}
        if self.metrics_path.is_file():
            with self.metrics_path.open("r", encoding="utf-8") as metrics_file:
                self.metrics = json.load(metrics_file)
        self.dataset_source = self.metrics.get("dataset_source", "unknown")
        model_names = self.model.names
        self.classes = [
            str(model_names[index]) for index in range(len(model_names))
        ]
        if self.classes != CLASS_NAMES:
            raise ValueError(
                f"YOLO checkpoint classes {self.classes} do not match "
                f"the app categories {CLASS_NAMES}."
            )

    def predict(self, image_input: Union[str, Path, Image.Image]) -> dict:
        """Analyze a flower image and return prediction, confidence, and guidance."""
        quality = image_quality(image_input)
        source = image_input if isinstance(image_input, Image.Image) else str(image_input)
        results = self.model.predict(
            source=source,
            imgsz=IMAGE_SIZE,
            verbose=False,
        )
        if not results or results[0].probs is None:
            raise RuntimeError("YOLO classification did not return class probabilities.")

        probabilities = results[0].probs.data.detach().cpu().numpy()
        if len(probabilities) != len(self.classes):
            raise RuntimeError(
                f"YOLO returned {len(probabilities)} class probabilities for "
                f"{len(self.classes)} configured classes."
            )
        probability_map = {
            label: round(float(probability), 4)
            for label, probability in zip(self.classes, probabilities)
        }
        sorted_indices = np.argsort(probabilities)[::-1]
        top_index = int(sorted_indices[0])
        second_index = int(sorted_indices[1]) if len(sorted_indices) > 1 else top_index
        top_class = self.classes[top_index]
        top_probability = float(probabilities[top_index])
        margin = top_probability - float(probabilities[second_index])

        uncertainty_reason = None
        if quality["sharpness"] < self.min_sharpness:
            uncertainty_reason = "Image appears blurry or lacks close-up petal detail."
        elif quality["mean_brightness"] < 0.08 or quality["mean_brightness"] > 0.94:
            uncertainty_reason = "Image exposure is too dark or overexposed."
        elif top_probability < self.confidence_threshold:
            uncertainty_reason = "Model confidence is below the reliability threshold."
        elif margin < self.min_margin and top_probability < 0.72:
            uncertainty_reason = "Visual symptoms overlap closely between multiple categories."

        final_prediction = "Uncertain" if uncertainty_reason else top_class
        guidance = CATEGORY_GUIDANCE.get(final_prediction, CATEGORY_GUIDANCE["Uncertain"])
        explanation = guidance["explanation"]
        if uncertainty_reason:
            explanation = f"{uncertainty_reason} {explanation}"

        return {
            "prediction": final_prediction,
            "raw_prediction": top_class,
            "confidence": round(top_probability, 4),
            "is_uncertain": uncertainty_reason is not None,
            "probabilities": probability_map,
            "explanation": explanation,
            "recommendation": guidance["recommendation"],
        }

    def get_info(self) -> dict:
        return {
            "model_type": self.metrics.get(
                "model_type", "Ultralytics YOLO classification model"
            ),
            "classes": self.classes + ["Uncertain"],
            "confidence_threshold": self.confidence_threshold,
            "dataset_source": self.dataset_source,
            "test_accuracy": self.metrics.get("test_accuracy"),
            "note": self.metrics.get("note", ""),
        }
