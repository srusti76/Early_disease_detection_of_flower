"""Environmental monitoring routes (manual readings and clearly labelled sample data)."""

from __future__ import annotations

import random
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request

from database import get_db, utc_now_iso
from routes.inspection_routes import build_environment_context, parse_optional_float

environment_bp = Blueprint("environment", __name__)


@environment_bp.route("/api/environment", methods=["GET", "POST"])
def environmental_records():
    """GET: Return historical readings. POST: Store a manual temperature & humidity reading."""
    db_path = Path(current_app.config["DATABASE_PATH"])

    if request.method == "POST":
        payload = request.get_json(silent=True) or request.form.to_dict()
        if not payload:
            return jsonify({"error": "Missing temperature and humidity payload."}), 400

        try:
            temperature = parse_optional_float(
                payload.get("temperature"), "temperature", -20.0, 80.0
            )
            humidity = parse_optional_float(
                payload.get("humidity"), "humidity", 0.0, 100.0
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        if temperature is None or humidity is None:
            return (
                jsonify({"error": "Both 'temperature' and 'humidity' are required."}),
                400,
            )

        ts = utc_now_iso()
        with get_db(db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO environmental_records (
                    temperature, humidity, is_sample, source_label, created_at
                ) VALUES (?, ?, 0, 'Manual Entry', ?)
                """,
                (temperature, humidity, ts),
            )
            row = conn.execute(
                "SELECT * FROM environmental_records WHERE id = ?", (cur.lastrowid,)
            ).fetchone()

        return (
            jsonify(
                {
                    "message": "Environmental reading recorded.",
                    "record": dict(row),
                    "context_note": build_environment_context(temperature, humidity),
                }
            ),
            201,
        )

    # GET /api/environment
    try:
        limit = min(max(int(request.args.get("limit", 50)), 1), 200)
    except ValueError:
        return jsonify({"error": "Parameter 'limit' must be an integer."}), 400

    with get_db(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM environmental_records
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    records = [dict(r) for r in reversed(rows)]
    latest = records[-1] if records else None
    return (
        jsonify(
            {
                "records": records,
                "latest": latest,
                "context_note": (
                    build_environment_context(latest["temperature"], latest["humidity"])
                    if latest
                    else "No environmental readings recorded yet."
                ),
            }
        ),
        200,
    )


@environment_bp.route("/api/environment/sample", methods=["POST"])
def generate_sample_environment():
    """Generate clearly labelled sample environmental data for prototype demonstration."""
    db_path = Path(current_app.config["DATABASE_PATH"])
    temperature = round(random.uniform(18.0, 31.0), 1)
    humidity = round(random.uniform(48.0, 91.0), 1)
    ts = utc_now_iso()

    with get_db(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO environmental_records (
                temperature, humidity, is_sample, source_label, created_at
            ) VALUES (?, ?, 1, 'Sample Data (Simulated)', ?)
            """,
            (temperature, humidity, ts),
        )
        row = conn.execute(
            "SELECT * FROM environmental_records WHERE id = ?", (cur.lastrowid,)
        ).fetchone()

    return (
        jsonify(
            {
                "message": "Sample environmental reading generated.",
                "record": dict(row),
                "context_note": build_environment_context(temperature, humidity),
            }
        ),
        201,
    )
