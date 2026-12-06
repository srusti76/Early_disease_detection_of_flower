"""Train and evaluate the YOLO flower-condition classifier."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "yolo_rose_classifier.pt"
DEFAULT_METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
YOLO_BASE_MODEL = "yolo11n-cls.pt"
IMAGE_SIZE = 224
CLASS_NAMES = ["Healthy", "Natural ageing", "Visible infection"]
FOLDER_LABELS = {
    "FRESH": "Healthy",
    "DRY": "Natural ageing",
    "DISEASED": "Visible infection",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_samples(archive_path: Path) -> list[tuple[str, int]]:
    """Map RosePixels top-level condition folders to app classification labels."""
    label_indices = {name: index for index, name in enumerate(CLASS_NAMES)}
    label_by_folder = {
        folder: label_indices[label] for folder, label in FOLDER_LABELS.items()
    }
    samples: list[tuple[str, int]] = []
    with zipfile.ZipFile(archive_path) as archive:
        for name in archive.namelist():
            parts = name.split("/")
            if len(parts) < 3 or Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label_index = label_by_folder.get(parts[1])
            if label_index is not None:
                samples.append((name, label_index))

    if not samples:
        raise ValueError(f"No supported RosePixels images found in {archive_path}")
    counts = Counter(label for _, label in samples)
    missing = [name for index, name in enumerate(CLASS_NAMES) if counts[index] < 2]
    if missing:
        raise ValueError(f"Dataset needs at least two images per class: {missing}")
    return samples


def stratified_split(
    samples: list[tuple[str, int]], test_fraction: float = 0.2, seed: int = 42
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Create reproducible train/validation splits while retaining every class."""
    by_label: dict[int, list[tuple[str, int]]] = {}
    for sample in samples:
        by_label.setdefault(sample[1], []).append(sample)

    rng = random.Random(seed)
    train_samples: list[tuple[str, int]] = []
    validation_samples: list[tuple[str, int]] = []
    for label_samples in by_label.values():
        rng.shuffle(label_samples)
        validation_count = max(1, round(len(label_samples) * test_fraction))
        validation_samples.extend(label_samples[:validation_count])
        train_samples.extend(label_samples[validation_count:])
    rng.shuffle(train_samples)
    rng.shuffle(validation_samples)
    return train_samples, validation_samples


def stage_classification_dataset(
    archive_path: Path,
    train_samples: list[tuple[str, int]],
    validation_samples: list[tuple[str, int]],
    staging_dir: Path,
) -> None:
    """Create YOLO's train/val class-folder layout with resized temporary images."""
    with zipfile.ZipFile(archive_path) as archive:
        for split_name, split_samples in (
            ("train", train_samples),
            ("val", validation_samples),
        ):
            for class_name in CLASS_NAMES:
                (staging_dir / split_name / class_name).mkdir(
                    parents=True, exist_ok=True
                )
            for sample_index, (archive_name, label_index) in enumerate(split_samples):
                target = (
                    staging_dir
                    / split_name
                    / CLASS_NAMES[label_index]
                    / f"{sample_index:06d}.jpg"
                )
                with archive.open(archive_name) as image_file:
                    with Image.open(image_file) as image:
                        square_image = ImageOps.fit(
                            image.convert("RGB"),
                            (IMAGE_SIZE, IMAGE_SIZE),
                            method=Image.Resampling.BICUBIC,
                        )
                        square_image.save(target, format="JPEG", quality=90)
                if sample_index and sample_index % 250 == 0:
                    print(
                        f"Prepared {split_name}: {sample_index}/"
                        f"{len(split_samples)} images",
                        flush=True,
                    )


def train_and_evaluate(
    dataset_zip: Path,
    *,
    epochs: int = 10,
    batch_size: int = 32,
    model_name: str = YOLO_BASE_MODEL,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict:
    """Train a pretrained YOLO classification model and save its best checkpoint."""
    dataset_zip = Path(dataset_zip)
    if not dataset_zip.is_file():
        raise FileNotFoundError(f"RosePixels ZIP not found: {dataset_zip}")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive integers")

    samples = collect_samples(dataset_zip)
    train_samples, validation_samples = stratified_split(samples)
    device = "0" if torch.cuda.is_available() else "cpu"

    with tempfile.TemporaryDirectory(prefix="floraguard-yolo-") as temporary_dir:
        staging_dir = Path(temporary_dir) / "dataset"
        stage_classification_dataset(
            dataset_zip, train_samples, validation_samples, staging_dir
        )
        print(
            f"Training {model_name} on {len(train_samples)} images; "
            f"validating on {len(validation_samples)} images using {device}.",
            flush=True,
        )

        model = YOLO(model_name)
        model.train(
            data=str(staging_dir),
            epochs=epochs,
            batch=batch_size,
            imgsz=IMAGE_SIZE,
            device=device,
            workers=0,
            project=str(Path(temporary_dir) / "runs"),
            name="rosepixels-yolo-classify",
            exist_ok=True,
            seed=42,
            deterministic=True,
            plots=False,
        )
        best_path = Path(model.trainer.best)
        if not best_path.is_file():
            raise FileNotFoundError(
                f"YOLO training did not produce its best checkpoint: {best_path}"
            )

        best_model = YOLO(str(best_path))
        validation_metrics = best_model.val(
            data=str(staging_dir),
            imgsz=IMAGE_SIZE,
            batch=batch_size,
            device=device,
            workers=0,
            plots=False,
            verbose=False,
        )
        test_accuracy = float(validation_metrics.top1)
        top5_accuracy = float(validation_metrics.top5)

        model_path = Path(model_path)
        metrics_path = Path(metrics_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_path, model_path)

    metrics = {
        "model_type": f"Ultralytics {model_name} classification",
        "dataset_source": f"RosePixels ZIP: {dataset_zip.name}",
        "source_folder_labels": FOLDER_LABELS,
        "classes": CLASS_NAMES,
        "train_samples": len(train_samples),
        "test_samples": len(validation_samples),
        "test_accuracy": round(test_accuracy, 4),
        "top5_accuracy": round(top5_accuracy, 4),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "note": (
            "RosePixels category labels are mapped as FRESH -> Healthy, "
            "DRY -> Natural ageing, and DISEASED -> Visible infection. "
            "Accuracy is from a held-out RosePixels validation split."
        ),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a YOLO flower-condition classifier from RosePixels."
    )
    parser.add_argument(
        "--dataset-zip",
        type=Path,
        required=True,
        help="Path to the RosePixels ZIP archive.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model", default=YOLO_BASE_MODEL)
    args = parser.parse_args()
    metrics = train_and_evaluate(
        args.dataset_zip,
        epochs=args.epochs,
        batch_size=args.batch_size,
        model_name=args.model,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
