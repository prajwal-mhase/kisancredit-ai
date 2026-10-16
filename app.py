from __future__ import annotations

import os
from collections import deque
from datetime import datetime, timezone
from itertools import count

from flask import Flask, jsonify, render_template, request

from utils.predictor import LoanRiskPredictor
from utils.preprocessing import RAW_FEATURES, get_model_features, validate_payload

app = Flask(__name__, static_folder="public/static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
predictor = LoanRiskPredictor()
recent_predictions = deque(maxlen=12)
prediction_counter = count(1)


def get_processing_overview() -> list[dict[str, object]]:
    metadata = predictor.metadata
    feature_map = get_model_features()
    return [
        {
            "stage": "Data Collection & Ingestion",
            "details": f"Imports source data with Pandas and merges profile and finance views using {metadata.get('ingestion_summary', {}).get('merge_key', 'application_id')}.",
        },
        {
            "stage": "Exploratory Data Analysis (EDA)",
            "details": "Uses NumPy summaries and saved visualizations to inspect distributions, class balance, and feature behavior.",
        },
        {
            "stage": "Preprocessing",
            "details": "Handles missing values, clips outliers with IQR logic, and balances the training split before model selection.",
        },
        {
            "stage": "Feature engineering",
            "details": "Builds derived financial indicators, categorical bands, and applies PCA for production dimensionality reduction.",
        },
        {
            "stage": "Model Selection",
            "details": f"Compares multiple models with cross-validation and hyperparameter tuning across {len(feature_map['numeric'])} numeric and {len(feature_map['categorical'])} categorical features.",
        },
        {
            "stage": "Model Export",
            "details": "Exports the final production model for deployment using Joblib and Pickle artifacts.",
        },
        {
            "stage": "Deployment & Monitoring",
            "details": f"Scores live applications with the deployed {metadata.get('selected_model', 'model')} classifier and records recent prediction checks for monitoring.",
        },
    ]


def build_admin_context() -> dict[str, object]:
    metadata = predictor.metadata
    recent_items = list(reversed(recent_predictions))
    return {
        "metadata": metadata,
        "health": {
            "status": "ok",
            "model": metadata.get("selected_model", "unknown"),
            "artifact_count": len(metadata.get("model_exports", [])),
            "recent_prediction_count": len(recent_predictions),
        },
        "processing_overview": get_processing_overview(),
        "feature_summary": {
            "raw_inputs": RAW_FEATURES,
            "engineered_numeric": get_model_features()["numeric"],
            "engineered_categorical": get_model_features()["categorical"],
        },
        "theory_summary": {
            "project_lifecycle": metadata.get("project_lifecycle", []),
            "pipeline_integration": metadata.get("pipeline_integration", []),
            "documentation_assets": metadata.get("documentation_assets", []),
            "robust_evaluation_metrics": metadata.get("robust_evaluation_metrics", []),
        },
        "recent_predictions": recent_items,
    }


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/admin", methods=["GET"])
def admin():
    return render_template("admin.html", **build_admin_context())


@app.route("/admin/data", methods=["GET"])
def admin_data():
    return jsonify(build_admin_context())


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": predictor.metadata.get("selected_model", "unknown")})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"status": "error", "message": "Request body must be a JSON object."}), 400

    validation = validate_payload(payload)

    if not validation.is_valid:
        return jsonify({"status": "error", "errors": validation.errors}), 400

    prediction = predictor.predict(validation.cleaned_payload)
    recent_predictions.append(
        {
            "id": next(prediction_counter),
            "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "inputs": validation.cleaned_payload,
            "prediction": prediction,
        }
    )
    return jsonify({"status": "success", "prediction": prediction})


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
    )
    return response


@app.errorhandler(404)
def not_found(_error):
    return jsonify({"status": "error", "message": "Endpoint not found."}), 404


@app.errorhandler(500)
def internal_error(_error):
    return jsonify({"status": "error", "message": "Internal server error."}), 500


if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "5000")),
        debug=False,
    )
