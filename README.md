# FloraGuard — Web-Based Smart Flower Infection Detection & Monitoring System

A modular web application built with **Python Flask, SQLite (`flower_detection.db`), HTML, CSS, JavaScript, and Chart.js** for analysing uploaded flower and bud images (tomato flowers and other horticultural varieties), recording environmental context, viewing inspection history, and managing alerts.

## Project Structure

- `app.py` — Flask application factory and server entry point.
- `config.py` — Upload rules, database path, classification categories, and thresholds.
- `database.py` — SQLite schema (`inspections`, `environmental_records`, `alerts`) and database operations.
- `image_utils.py` — Image upload format, size, and integrity validation plus organized storage under `data/uploads/`.
- `ml_predictor.py` — YOLO prediction integration returning category, confidence score, explanation, recommendation, and uncertainty handling.
- `ml_model/` — YOLO classification training/evaluation (`train.py`) and image-quality checks (`features.py`).
- `routes/` — Modular Flask blueprints (`dashboard_routes.py`, `inspection_routes.py`, `environment_routes.py`).
- `templates/` & `static/` — Farmer-friendly green-and-white web UI (`index.html`, `css/style.css`, `js/app.js`).
- `tests/` — Automated unit and API integration tests (`test_app.py`).

## Quick Start

1. Install dependencies (from `smart_flower_web/`):
   ```powershell
   pip install -r requirements.txt
   ```
2. Train the YOLO classifier from the RosePixels archive (the trained checkpoint is required to start the app):
   ```powershell
   python -m ml_model.train --dataset-zip "C:\Users\srusti\Downloads\RosePixels (1).zip"
   ```
   The trainer starts from pretrained Ultralytics `yolo11n-cls.pt` weights, makes a stratified train/validation split, and temporarily prepares resized images in YOLO's classification folder format. It saves the best checkpoint to `ml_model/artifacts/yolo_rose_classifier.pt` and held-out metrics to `ml_model/artifacts/model_metrics.json`. The RosePixels folders map to app categories as `FRESH` -> `Healthy`, `DRY` -> `Natural ageing`, and `DISEASED` -> `Visible infection`.

   This app uses YOLO classification, not object detection. ERWIAM contains bounding-box labels for a separate one-class detection task, so it is not used in this classifier training.
3. Start the Flask web application:
   ```powershell
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.
4. Run automated tests:
   ```powershell
   python -m unittest discover -s tests -v
   ```
