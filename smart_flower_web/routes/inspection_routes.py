"""Image inspection upload, ML analysis, and inspection history API routes."""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, current_app, jsonify, request, send_from_directory

from config import CLASSIFICATION_CATEGORIES
from database import create_inspection_record, get_db
from image_utils import ImageValidationError, validate_and_save_image

inspection_bp = Blueprint("inspection", __name__)


def parse_optional_float(raw: object, name: str, min_val: float, max_val: float) -> float | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"Field '{name}' must be a valid number.")
    if val < min_val or val > max_val:
        raise ValueError(f"Field '{name}' must be between {min_val} and {max_val}.")
    return round(val, 2)


def build_environment_context(temperature: float | None, humidity: float | None) -> str:
    """Provide contextual risk notes without treating sensor values as proof of infection."""
    if temperature is None or humidity is None:
        return "No temperature/humidity readings attached to this inspection."
    if humidity >= 80.0 and 15.0 <= temperature <= 26.0:
        return (
            "Context note: High relative humidity and mild temperatures can favour fungal spread "
            "(environmental readings provide context only and do not independently confirm infection)."
        )
    if humidity >= 75.0:
        return (
            "Context note: Elevated humidity recorded (context only; diagnosis relies on flower image analysis)."
        )
    return "Context note: Temperature and humidity are within normal monitoring ranges."


@inspection_bp.route("/api/inspect", methods=["POST"])
def inspect_flower_image():
    """Upload a flower or bud image, validate it, run ML prediction, and store results."""
    file = request.files.get("image")
    upload_root = Path(current_app.config["UPLOAD_DIR"])

    try:
        temperature = parse_optional_float(
            request.form.get("temperature"), "temperature", -20.0, 80.0
        )
        humidity = parse_optional_float(
            request.form.get("humidity"), "humidity", 0.0, 100.0
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        rel_path, saved_path = validate_and_save_image(file, upload_root)
    except ImageValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    predictor = current_app.config.get("ML_PREDICTOR")
    if predictor is None:
        return jsonify({"error": "ML predictor is not initialized."}), 500

    ml_result = predictor.predict(saved_path)
    is_sample_env = 1 if str(request.form.get("is_sample_env", "")).lower() in {"1", "true"} else 0

    db_path = Path(current_app.config["DATABASE_PATH"])
    with get_db(db_path) as conn:
        created = create_inspection_record(
            conn,
            image_filename=rel_path,
            prediction=ml_result["prediction"],
            confidence=ml_result["confidence"],
            temperature=temperature,
            humidity=humidity,
            explanation=ml_result["explanation"],
            recommendation=ml_result["recommendation"],
            is_sample_env=is_sample_env,
        )

    return (
        jsonify(
            {
                "message": "Flower image analysed and recorded.",
                "inspection": created["inspection"],
                "alert": created["alert"],
                "probabilities": ml_result["probabilities"],
                "environment_context": build_environment_context(temperature, humidity),
            }
        ),
        201,
    )


@inspection_bp.route("/api/history", methods=["GET"])
def list_history():
    """Return inspection records filtered by date and/or prediction category."""
    date_filter = (request.args.get("date") or "").strip()
    prediction_filter = (request.args.get("prediction") or "").strip()

    try:
        limit = min(max(int(request.args.get("limit", 100)), 1), 300)
    except ValueError:
        return jsonify({"error": "Parameter 'limit' must be an integer."}), 400

    clauses = []
    params: list[object] = []

    if date_filter:
        clauses.append("substr(created_at, 1, 10) = ?")
        params.append(date_filter)
    if prediction_filter:
        if prediction_filter not in CLASSIFICATION_CATEGORIES:
            return (
                jsonify(
                    {
                        "error": (
                            f"Invalid prediction filter '{prediction_filter}'. "
                            f"Allowed: {CLASSIFICATION_CATEGORIES}"
                        )
                    }
                ),
                400,
            )
        clauses.append("prediction = ?")
        params.append(prediction_filter)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    db_path = Path(current_app.config["DATABASE_PATH"])

    with get_db(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM inspections
            {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            [*params, limit],
        ).fetchall()

    records = []
    for row in rows:
        item = dict(row)
        item["image_url"] = f"/uploads/{item['image_filename']}"
        records.append(item)

    return jsonify({"records": records, "total": len(records)}), 200


@inspection_bp.route("/api/history/<int:inspection_id>", methods=["GET"])
def get_history_detail(inspection_id: int):
    """Return full details for a single inspection record including any linked alert."""
    db_path = Path(current_app.config["DATABASE_PATH"])
    with get_db(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM inspections WHERE id = ?", (inspection_id,)
        ).fetchone()
        if row is None:
            return jsonify({"error": "Inspection record not found."}), 404
        alert_row = conn.execute(
            "SELECT * FROM alerts WHERE inspection_id = ?", (inspection_id,)
        ).fetchone()

    record = dict(row)
    record["image_url"] = f"/uploads/{record['image_filename']}"
    record["environment_context"] = build_environment_context(
        record.get("temperature"), record.get("humidity")
    )

    return (
        jsonify(
            {
                "record": record,
                "alert": dict(alert_row) if alert_row else None,
            }
        ),
        200,
    )


@inspection_bp.route("/uploads/<path:filename>", methods=["GET"])
def serve_uploaded_image(filename: str):
    """Safely serve stored flower inspection images."""
    upload_dir = Path(current_app.config["UPLOAD_DIR"]).resolve()
    return send_from_directory(upload_dir, filename)
