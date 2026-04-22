from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd

from utils.preprocessing import RAW_FEATURES


BASE_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "loan_risk_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"


class LoanRiskPredictor:
    def __init__(self, model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH):
        self.model = joblib.load(model_path)
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    def predict(self, payload: Dict[str, float]) -> Dict[str, object]:
        input_frame = pd.DataFrame([[payload[field] for field in RAW_FEATURES]], columns=RAW_FEATURES)
        approval_probability = float(self.model.predict_proba(input_frame)[0][1])
        risk_probability = 1.0 - approval_probability

        if approval_probability >= 0.70:
            risk_category = "Low"
            recommendation = "Eligible for streamlined review."
        elif approval_probability >= 0.45:
            risk_category = "Medium"
            recommendation = "Needs standard underwriting checks."
        else:
            risk_category = "High"
            recommendation = "Requires manual assessment before approval."

        top_factors = self.metadata.get("explainability", [])[:5]

        return {
            "approval_probability": round(approval_probability, 4),
            "risk_probability": round(risk_probability, 4),
            "risk_category": risk_category,
            "recommended_action": recommendation,
            "model_name": self.metadata.get("selected_model", "Unknown"),
            "top_risk_drivers": top_factors,
        }
