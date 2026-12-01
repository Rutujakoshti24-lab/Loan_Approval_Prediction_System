"""Flask application serving multi-algorithm loan approval classification."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from model_service import LoanModelRegistry

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
registry = LoanModelRegistry(base_dir=BASE_DIR)


@app.route("/")
def home() -> str:
    """Render the interactive multi-algorithm loan approval dashboard."""
    models_info = registry.list_models_info()
    recommended_id = registry.get_recommended_id()
    dataset_meta = {
        "dataset_source": registry.metadata.get("dataset_source", "pretrained"),
        "train_samples": registry.metadata.get("train_samples", 0),
        "test_samples": registry.metadata.get("test_samples", 0),
    }
    return render_template(
        "index.html",
        models_info=models_info,
        recommended_id=recommended_id,
        dataset_meta=dataset_meta,
    )


@app.route("/health", methods=["GET"])
def health() -> tuple[Any, int]:
    """Deployment health-check endpoint."""
    return (
        jsonify(
            {
                "status": "ok",
                "models_loaded": len(registry.models),
                "available_models": list(registry.models.keys()),
                "recommended_model": registry.get_recommended_id(),
            }
        ),
        200,
    )


@app.route("/api/models", methods=["GET"])
def list_models() -> tuple[Any, int]:
    """Return available classification algorithms, metrics, and recommendation details."""
    return (
        jsonify(
            {
                "recommended_model": registry.get_recommended_id(),
                "best_evaluated_model": registry.metadata.get(
                    "best_evaluated_model", registry.get_recommended_id()
                ),
                "dataset_source": registry.metadata.get("dataset_source", "unknown"),
                "test_samples": registry.metadata.get("test_samples", 0),
                "models": registry.list_models_info(),
            }
        ),
        200,
    )


@app.route("/predict", methods=["POST"])
def predict() -> tuple[Any, int]:
    """Predict loan approval across all loaded classifiers."""
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            payload = request.form.to_dict()

        selected_model = str(payload.get("model", "ensemble")).strip() or "ensemble"
        result = registry.predict(payload, selected_model=selected_model)
        return jsonify(result), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug, host="0.0.0.0", port=port)
