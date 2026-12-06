"""Dashboard summary, alerts management, health check, and UI entry routes."""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, current_app, jsonify, render_template, request

from database import get_db, utc_now_iso

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/", methods=["GET"])
def index():
    """Serve the farmer-friendly web dashboard."""
    return render_template("index.html")


@dashboard_bp.route("/health", methods=["GET"])
def health():
    """Check Flask backend and SQLite database health."""
    db_path = Path(current_app.config["DATABASE_PATH"])
    try:
        with get_db(db_path) as conn:
            conn.execute("SELECT 1").fetchone()
    except Exception as exc:
        return jsonify({"status": "error", "error": str(exc)}), 500

    return (
        jsonify(
            {
                "status": "ok",
                "database": "connected",
                "ml_loaded": current_app.config.get("ML_PREDICTOR") is not None,
                "timestamp": utc_now_iso(),
            }
        ),
        200,
    )


@dashboard_bp.route("/api/dashboard", methods=["GET"])
def dashboard_summary():
    """Return KPI counts, category chart data, recent activity, and latest alerts."""
    db_path = Path(current_app.config["DATABASE_PATH"])

    with get_db(db_path) as conn:
        stats = conn.execute(
            """
            SELECT
                COUNT(*) AS total_inspected,
                SUM(CASE WHEN prediction = 'Healthy' THEN 1 ELSE 0 END) AS healthy_count,
                SUM(CASE WHEN prediction = 'Suspected infection' THEN 1 ELSE 0 END) AS suspected_count,
                SUM(CASE WHEN prediction = 'Visible infection' THEN 1 ELSE 0 END) AS visible_count,
                SUM(CASE WHEN prediction = 'Natural ageing' THEN 1 ELSE 0 END) AS natural_ageing_count,
                SUM(CASE WHEN prediction = 'Physical damage' THEN 1 ELSE 0 END) AS physical_damage_count,
                SUM(CASE WHEN prediction = 'Uncertain' THEN 1 ELSE 0 END) AS uncertain_count
            FROM inspections
            """
        ).fetchone()

        active_alerts_row = conn.execute(
            "SELECT COUNT(*) AS active_count FROM alerts WHERE status = 'Active'"
        ).fetchone()

        recent_rows = conn.execute(
            """
            SELECT * FROM inspections
            ORDER BY created_at DESC, id DESC
            LIMIT 6
            """
        ).fetchall()

        latest_alerts_rows = conn.execute(
            """
            SELECT a.*, i.image_filename, i.prediction, i.confidence
            FROM alerts a
            JOIN inspections i ON a.inspection_id = i.id
            ORDER BY a.created_at DESC, a.id DESC
            LIMIT 5
            """
        ).fetchall()

    recent_activity = []
    for r in recent_rows:
        item = dict(r)
        item["image_url"] = f"/uploads/{item['image_filename']}"
        recent_activity.append(item)

    latest_alerts = []
    for a in latest_alerts_rows:
        item = dict(a)
        item["image_url"] = f"/uploads/{item['image_filename']}"
        latest_alerts.append(item)

    summary = {k: (stats[k] or 0) for k in stats.keys()}
    summary["active_alerts_count"] = (
        active_alerts_row["active_count"] if active_alerts_row else 0
    )

    return (
        jsonify(
            {
                "summary": summary,
                "recent_activity": recent_activity,
                "latest_alerts": latest_alerts,
            }
        ),
        200,
    )


@dashboard_bp.route("/api/alerts", methods=["GET"])
def list_alerts():
    """Return all alert records associated with their flower inspection images."""
    db_path = Path(current_app.config["DATABASE_PATH"])
    status_filter = (request.args.get("status") or "").strip()

    where_sql = ""
    params: list[object] = []
    if status_filter:
        where_sql = "WHERE a.status = ?"
        params.append(status_filter)

    with get_db(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT a.*, i.image_filename, i.prediction, i.confidence, i.temperature, i.humidity
            FROM alerts a
            JOIN inspections i ON a.inspection_id = i.id
            {where_sql}
            ORDER BY a.created_at DESC, a.id DESC
            """,
            params,
        ).fetchall()

    alerts = []
    for r in rows:
        item = dict(r)
        item["image_url"] = f"/uploads/{item['image_filename']}"
        alerts.append(item)

    return jsonify({"alerts": alerts, "total": len(alerts)}), 200


@dashboard_bp.route("/api/alerts/<int:alert_id>/status", methods=["POST"])
def update_alert_status(alert_id: int):
    """Update alert status (Active, Reviewed, Resolved)."""
    payload = request.get_json(silent=True) or {}
    new_status = (payload.get("status") or "").strip()
    if new_status not in {"Active", "Reviewed", "Resolved"}:
        return (
            jsonify({"error": "Field 'status' must be 'Active', 'Reviewed', or 'Resolved'."}),
            400,
        )

    db_path = Path(current_app.config["DATABASE_PATH"])
    with get_db(db_path) as conn:
        cur = conn.execute(
            "UPDATE alerts SET status = ? WHERE id = ?", (new_status, alert_id)
        )
        if cur.rowcount == 0:
            return jsonify({"error": "Alert not found."}), 404
        updated = conn.execute(
            "SELECT * FROM alerts WHERE id = ?", (alert_id,)
        ).fetchone()

    return jsonify({"message": "Alert status updated.", "alert": dict(updated)}), 200


@dashboard_bp.route("/api/model-info", methods=["GET"])
def model_info():
    """Return metadata for the active flower classification model."""
    predictor = current_app.config.get("ML_PREDICTOR")
    if predictor is None:
        return jsonify({"loaded": False}), 200
    return jsonify({"loaded": True, **predictor.get_info()}), 200
