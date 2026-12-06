"""Flask application entry point for FloraGuard Smart Flower Infection Detection."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask
from flask_cors import CORS

from config import DATABASE_PATH, UPLOAD_DIR
from database import init_db
from ml_predictor import FlowerPredictor
from routes.dashboard_routes import dashboard_bp
from routes.environment_routes import environment_bp
from routes.inspection_routes import inspection_bp


def create_app(test_config: dict | None = None, load_ml: bool = True) -> Flask:
    """Create and configure the Flask web application."""
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    CORS(app)

    app.config["DATABASE_PATH"] = DATABASE_PATH
    app.config["UPLOAD_DIR"] = UPLOAD_DIR
    app.config["ML_PREDICTOR"] = None

    if test_config:
        app.config.update(test_config)

    db_path = Path(app.config["DATABASE_PATH"])
    upload_dir = Path(app.config["UPLOAD_DIR"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    init_db(db_path)

    if load_ml:
        app.config["ML_PREDICTOR"] = FlowerPredictor()

    app.register_blueprint(dashboard_bp)
    app.register_blueprint(inspection_bp)
    app.register_blueprint(environment_bp)

    return app


app = create_app()

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print(f"FloraGuard Smart Flower Web Dashboard running at http://{host}:{port}")
    app.run(host=host, port=port, debug=False)
