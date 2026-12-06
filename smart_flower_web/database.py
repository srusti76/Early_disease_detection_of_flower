"""SQLite database initialization and data access helpers for flower_detection.db."""

from __future__ import annotations
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from config import DATABASE_PATH

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_filename TEXT NOT NULL,
    prediction TEXT NOT NULL,
    confidence REAL NOT NULL,
    temperature REAL,
    humidity REAL,
    explanation TEXT NOT NULL DEFAULT '',
    recommendation TEXT NOT NULL DEFAULT '',
    is_sample_env INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS environmental_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    temperature REAL NOT NULL,
    humidity REAL NOT NULL,
    is_sample INTEGER NOT NULL DEFAULT 0,
    source_label TEXT NOT NULL DEFAULT 'Manual Entry',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER NOT NULL,
    alert_type TEXT NOT NULL,
    alert_level TEXT NOT NULL,
    message TEXT NOT NULL,
    suggested_action TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Active',
    created_at TEXT NOT NULL,
    FOREIGN KEY (inspection_id) REFERENCES inspections(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_inspections_created ON inspections(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_inspections_pred ON inspections(prediction);
CREATE INDEX IF NOT EXISTS idx_env_created ON environmental_records(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_created ON alerts(created_at DESC);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: Path | None = None) -> Path:
    """Create database directory and initialize all tables."""
    target = Path(db_path) if db_path else DATABASE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    return target


@contextmanager
def get_db(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row dict access, committing or rolling back cleanly."""
    target = Path(db_path) if db_path else DATABASE_PATH
    conn = sqlite3.connect(target, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def create_inspection_record(
    conn: sqlite3.Connection,
    *,
    image_filename: str,
    prediction: str,
    confidence: float,
    temperature: float | None,
    humidity: float | None,
    explanation: str,
    recommendation: str,
    is_sample_env: int = 0,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Insert an inspection record and optionally link an environmental reading & alert."""
    ts = created_at or utc_now_iso()
    cur = conn.execute(
        """
        INSERT INTO inspections (
            image_filename, prediction, confidence, temperature, humidity,
            explanation, recommendation, is_sample_env, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            image_filename,
            prediction,
            round(float(confidence), 4),
            temperature,
            humidity,
            explanation,
            recommendation,
            is_sample_env,
            ts,
        ),
    )
    inspection_id = cur.lastrowid

    # If environmental values were provided alongside the image, store them in environmental_records too
    if temperature is not None and humidity is not None:
        conn.execute(
            """
            INSERT INTO environmental_records (
                temperature, humidity, is_sample, source_label, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                temperature,
                humidity,
                is_sample_env,
                "Inspection Sample" if is_sample_env else "Inspection Entry",
                ts,
            ),
        )

    alert_row = None
    if prediction in {"Suspected infection", "Visible infection"}:
        if prediction == "Visible infection":
            alert_type = "Visible Flower Infection"
            alert_level = "High"
            message = (
                f"Visible signs of flower infection detected ({confidence * 100:.1f}% confidence)."
            )
            suggested_action = (
                "Inspect the plant immediately, remove heavily affected blossoms if appropriate, "
                "and check neighboring plants for spread."
            )
        else:
            alert_type = "Suspected Flower Infection"
            alert_level = "Warning"
            message = (
                f"Early or suspected infection symptoms detected ({confidence * 100:.1f}% confidence)."
            )
            suggested_action = (
                "Monitor this plant closely over the next 24–48 hours and verify flower petals "
                "under natural light."
            )

        a_cur = conn.execute(
            """
            INSERT INTO alerts (
                inspection_id, alert_type, alert_level, message, suggested_action, status, created_at
            ) VALUES (?, ?, ?, ?, ?, 'Active', ?)
            """,
            (inspection_id, alert_type, alert_level, message, suggested_action, ts),
        )
        alert_row = dict(
            conn.execute("SELECT * FROM alerts WHERE id = ?", (a_cur.lastrowid,)).fetchone()
        )

    inspection_row = dict(
        conn.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
    )
    inspection_row["image_url"] = f"/uploads/{inspection_row['image_filename']}"
    return {"inspection": inspection_row, "alert": alert_row}
