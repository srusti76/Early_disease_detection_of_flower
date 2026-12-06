"""Automated tests covering upload validation, ML prediction, DB storage, history, environment, and alerts."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from app import create_app
from ml_model.train import (
    CLASS_NAMES,
    collect_samples,
    stage_classification_dataset,
    stratified_split,
)
from ml_predictor import FlowerPredictor


def make_jpeg_bytes() -> bytes:
    img = Image.new("RGB", (128, 128), (38, 90, 34))
    draw = ImageDraw.Draw(img)
    draw.ellipse((26, 34, 102, 110), fill=(242, 188, 74))
    draw.ellipse((52, 58, 76, 82), fill=(220, 160, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class StubPredictor:
    def __init__(self) -> None:
        self.results = deque(
            [
                ("Healthy", 0.96),
                ("Visible infection", 0.93),
                ("Uncertain", 0.51),
            ]
        )

    def predict(self, image_input: Path) -> dict:
        prediction, confidence = self.results.popleft()
        return {
            "prediction": prediction,
            "confidence": confidence,
            "explanation": "Test prediction.",
            "recommendation": "Test recommendation.",
            "probabilities": {prediction: confidence},
        }


class SmartFlowerWebTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.app = create_app(
            test_config={
                "TESTING": True,
                "DATABASE_PATH": root / "flower_detection.db",
                "UPLOAD_DIR": root / "uploads",
            },
            load_ml=False,
        )
        self.app.config["ML_PREDICTOR"] = StubPredictor()
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_health_and_frontend_page(self) -> None:
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.get_json()["status"], "ok")

        with self.client.get("/") as page:
            self.assertEqual(page.status_code, 200)
            self.assertIn(b"FloraGuard", page.data)
            self.assertIn(b"Image Inspection", page.data)

    def test_upload_validation_errors(self) -> None:
        r1 = self.client.post("/api/inspect", data={})
        self.assertEqual(r1.status_code, 400)

        r2 = self.client.post(
            "/api/inspect",
            data={"image": (io.BytesIO(b"hello"), "bad.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r2.status_code, 400)

        r3 = self.client.post(
            "/api/inspect",
            data={"image": (io.BytesIO(b"notanimage"), "bad.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r3.status_code, 400)

    def test_inspect_healthy_infected_uncertain_history_and_alerts(self) -> None:
        # 1. Healthy upload
        r_healthy = self.client.post(
            "/api/inspect",
            data={
                "image": (io.BytesIO(make_jpeg_bytes()), "healthy.jpg"),
                "temperature": "24.5",
                "humidity": "62.0",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r_healthy.status_code, 201)
        body_h = r_healthy.get_json()
        self.assertEqual(body_h["inspection"]["prediction"], "Healthy")
        self.assertIsNone(body_h["alert"])

        # 2. Visible infection upload -> should trigger High Alert linked to inspection
        r_inf = self.client.post(
            "/api/inspect",
            data={
                "image": (io.BytesIO(make_jpeg_bytes()), "infected.jpg"),
                "temperature": "21.0",
                "humidity": "86.0",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r_inf.status_code, 201)
        body_i = r_inf.get_json()
        self.assertEqual(body_i["inspection"]["prediction"], "Visible infection")
        self.assertIsNotNone(body_i["alert"])
        self.assertEqual(body_i["alert"]["alert_level"], "High")
        self.assertEqual(body_i["alert"]["inspection_id"], body_i["inspection"]["id"])

        # 3. Uncertain prediction
        r_unc = self.client.post(
            "/api/inspect",
            data={"image": (io.BytesIO(make_jpeg_bytes()), "blurry.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r_unc.status_code, 201)
        self.assertEqual(r_unc.get_json()["inspection"]["prediction"], "Uncertain")

        # 4. Serve uploaded image
        with self.client.get(body_i["inspection"]["image_url"]) as img_resp:
            self.assertEqual(img_resp.status_code, 200)

        # 5. Dashboard summary
        dash = self.client.get("/api/dashboard").get_json()
        self.assertEqual(dash["summary"]["total_inspected"], 3)
        self.assertEqual(dash["summary"]["healthy_count"], 1)
        self.assertEqual(dash["summary"]["visible_count"], 1)
        self.assertEqual(dash["summary"]["uncertain_count"], 1)
        self.assertEqual(dash["summary"]["active_alerts_count"], 1)

        # 6. History filtering & single record detail
        hist = self.client.get("/api/history?prediction=Visible+infection").get_json()
        self.assertEqual(hist["total"], 1)
        detail = self.client.get(f"/api/history/{body_i['inspection']['id']}").get_json()
        self.assertIsNotNone(detail["alert"])

        # 7. Alerts status update
        alerts = self.client.get("/api/alerts").get_json()["alerts"]
        self.assertEqual(len(alerts), 1)
        upd = self.client.post(
            f"/api/alerts/{alerts[0]['id']}/status", json={"status": "Resolved"}
        )
        self.assertEqual(upd.status_code, 200)
        self.assertEqual(upd.get_json()["alert"]["status"], "Resolved")

    def test_environment_manual_and_sample_routes(self) -> None:
        r_manual = self.client.post(
            "/api/environment", json={"temperature": 25.2, "humidity": 71.0}
        )
        self.assertEqual(r_manual.status_code, 201)
        self.assertEqual(r_manual.get_json()["record"]["is_sample"], 0)

        r_sample = self.client.post("/api/environment/sample")
        self.assertEqual(r_sample.status_code, 201)
        self.assertEqual(r_sample.get_json()["record"]["is_sample"], 1)

        env_list = self.client.get("/api/environment").get_json()
        self.assertEqual(len(env_list["records"]), 2)

    def test_rosepixels_zip_labels_and_stratified_split(self) -> None:
        archive_path = Path(self.tmp.name) / "rosepixels.zip"
        image_bytes = make_jpeg_bytes()
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("RosePixels/FRESH/fresh.jpg", image_bytes)
            archive.writestr("RosePixels/FRESH/fresh-2.jpg", image_bytes)
            archive.writestr("RosePixels/DRY/BI-COLOR/dry.jpg", image_bytes)
            archive.writestr("RosePixels/DRY/RED/dry-2.jpg", image_bytes)
            archive.writestr("RosePixels/DISEASED/diseased.jpg", image_bytes)
            archive.writestr("RosePixels/DISEASED/diseased-2.jpg", image_bytes)

        samples = collect_samples(archive_path)
        train_samples, test_samples = stratified_split(samples)
        staging_path = Path(self.tmp.name) / "yolo-data"
        stage_classification_dataset(
            archive_path, train_samples, test_samples, staging_path
        )
        expected_labels = {
            "RosePixels/FRESH/fresh.jpg": CLASS_NAMES.index("Healthy"),
            "RosePixels/FRESH/fresh-2.jpg": CLASS_NAMES.index("Healthy"),
            "RosePixels/DRY/BI-COLOR/dry.jpg": CLASS_NAMES.index("Natural ageing"),
            "RosePixels/DRY/RED/dry-2.jpg": CLASS_NAMES.index("Natural ageing"),
            "RosePixels/DISEASED/diseased.jpg": CLASS_NAMES.index("Visible infection"),
            "RosePixels/DISEASED/diseased-2.jpg": CLASS_NAMES.index("Visible infection"),
        }
        self.assertEqual(dict(samples), expected_labels)
        self.assertEqual(len(train_samples), 3)
        self.assertEqual(len(test_samples), 3)
        expected_class_ids = set(range(len(CLASS_NAMES)))
        self.assertEqual({label for _, label in train_samples}, expected_class_ids)
        self.assertEqual({label for _, label in test_samples}, expected_class_ids)
        for class_name in CLASS_NAMES:
            train_files = list((staging_path / "train" / class_name).glob("*.jpg"))
            validation_files = list((staging_path / "val" / class_name).glob("*.jpg"))
            self.assertEqual(len(train_files), 1)
            self.assertEqual(len(validation_files), 1)

    def test_yolo_predictor_returns_class_probabilities(self) -> None:
        model_path = Path(self.tmp.name) / "fake-yolo.pt"
        model_path.write_bytes(b"test checkpoint placeholder")
        metrics_path = Path(self.tmp.name) / "metrics.json"
        metrics_path.write_text(
            json.dumps({"dataset_source": "test fixture"}), encoding="utf-8"
        )

        class FakeYOLO:
            names = dict(enumerate(CLASS_NAMES))

            def __init__(self, path: str) -> None:
                self.path = path

            class FakeTensor:
                def detach(self) -> "FakeYOLO.FakeTensor":
                    return self

                def cpu(self) -> "FakeYOLO.FakeTensor":
                    return self

                def numpy(self) -> np.ndarray:
                    return np.asarray([0.1, 0.2, 0.7], dtype=np.float32)

            def predict(self, **kwargs: object) -> list[SimpleNamespace]:
                probabilities = SimpleNamespace(data=self.FakeTensor())
                return [SimpleNamespace(probs=probabilities)]

        with patch("ml_predictor.YOLO", FakeYOLO):
            predictor = FlowerPredictor(
                model_path=model_path,
                metrics_path=metrics_path,
                confidence_threshold=0.0,
                min_sharpness=0.0,
                min_margin=0.0,
            )
            with Image.open(io.BytesIO(make_jpeg_bytes())) as image:
                result = predictor.predict(image)

        self.assertIn(result["raw_prediction"], CLASS_NAMES)
        self.assertEqual(result["prediction"], "Visible infection")
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=3)
        self.assertEqual(predictor.get_info()["dataset_source"], "test fixture")


if __name__ == "__main__":
    unittest.main()
