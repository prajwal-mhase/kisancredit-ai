from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from utils.predictor import LoanRiskPredictor
from utils.preprocessing import validate_payload


app = Flask(__name__)
predictor = LoanRiskPredictor()


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", metadata=predictor.metadata)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": predictor.metadata.get("selected_model", "unknown")})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    validation = validate_payload(payload)

    if not validation.is_valid:
        return jsonify({"status": "error", "errors": validation.errors}), 400

    prediction = predictor.predict(validation.cleaned_payload)
    return jsonify({"status": "success", "prediction": prediction})


@app.errorhandler(404)
def not_found(_error):
    return jsonify({"status": "error", "message": "Endpoint not found."}), 404


@app.errorhandler(500)
def internal_error(_error):
    return jsonify({"status": "error", "message": "Internal server error."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
