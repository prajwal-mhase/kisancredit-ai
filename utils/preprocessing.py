from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


RAW_FEATURES: List[str] = [
    "age",
    "income",
    "assets",
    "credit_score",
    "debt_to_income_ratio",
    "existing_loan",
    "criminal_record",
]


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    cleaned_payload: Dict[str, float]
    errors: Dict[str, str]


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Cap numeric values using IQR bounds learned from the training data."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor
        self.bounds_: Dict[str, tuple[float, float]] = {}

    def fit(self, X, y=None):
        df = pd.DataFrame(X).copy()
        numeric_columns = [
            "age",
            "income",
            "assets",
            "credit_score",
            "debt_to_income_ratio",
        ]

        for column in numeric_columns:
            series = pd.to_numeric(df.get(column), errors="coerce")
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - (self.factor * iqr)
            upper = q3 + (self.factor * iqr)
            self.bounds_[column] = (lower, upper)
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        for column, (lower, upper) in self.bounds_.items():
            if column not in df.columns:
                continue
            numeric_series = pd.to_numeric(df[column], errors="coerce")
            df[column] = numeric_series.clip(lower=lower, upper=upper)
        return df


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-inspired features for the loan-risk model."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()

        for column in RAW_FEATURES:
            if column not in df.columns:
                df[column] = np.nan

        df = df[RAW_FEATURES]

        numeric_columns = [
            "age",
            "income",
            "assets",
            "credit_score",
            "debt_to_income_ratio",
        ]
        for column in numeric_columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        df["existing_loan"] = pd.to_numeric(df["existing_loan"], errors="coerce").fillna(0).astype(int).astype(str)
        df["criminal_record"] = pd.to_numeric(df["criminal_record"], errors="coerce").fillna(0).astype(int).astype(str)

        df["total_income"] = df["income"] + (df["assets"] * 0.02)
        df["estimated_loan_amount"] = (df["income"] * 0.40) + (df["assets"] * 0.08)
        df["emi"] = df["estimated_loan_amount"] / 60.0
        df["debt_to_income"] = df["debt_to_income_ratio"]
        df["balance_income"] = (df["income"] * (1 - df["debt_to_income_ratio"])) - df["emi"]
        df["asset_to_income_ratio"] = df["assets"] / np.maximum(df["income"], 1.0)
        df["credit_income_interaction"] = df["credit_score"] * np.log1p(df["income"])

        df["age_group"] = pd.cut(
            df["age"],
            bins=[0, 29, 45, 60, np.inf],
            labels=["young", "established", "experienced", "senior"],
        ).astype(str)
        df["credit_band"] = pd.cut(
            df["credit_score"],
            bins=[0, 600, 700, 780, np.inf],
            labels=["poor", "fair", "good", "excellent"],
        ).astype(str)
        df["asset_tier"] = pd.cut(
            df["assets"],
            bins=[0, 150000, 350000, 650000, np.inf],
            labels=["starter", "growing", "strong", "premium"],
        ).astype(str)

        return df


def get_model_features() -> Dict[str, List[str]]:
    return {
        "numeric": [
            "age",
            "income",
            "assets",
            "credit_score",
            "debt_to_income_ratio",
            "total_income",
            "estimated_loan_amount",
            "emi",
            "debt_to_income",
            "balance_income",
            "asset_to_income_ratio",
            "credit_income_interaction",
        ],
        "categorical": [
            "existing_loan",
            "criminal_record",
            "age_group",
            "credit_band",
            "asset_tier",
        ],
    }


def validate_payload(payload: Dict[str, object]) -> ValidationResult:
    errors: Dict[str, str] = {}
    cleaned_payload: Dict[str, float] = {}

    ranges = {
        "age": (18, 100),
        "income": (0, 10_000_000),
        "assets": (0, 100_000_000),
        "credit_score": (300, 900),
        "debt_to_income_ratio": (0, 1),
    }

    for field in RAW_FEATURES:
        value = payload.get(field)
        if value is None or value == "":
            errors[field] = "This field is required."
            continue

        if field in {"existing_loan", "criminal_record"}:
            if str(value) not in {"0", "1"}:
                errors[field] = "Value must be 0 or 1."
                continue
            cleaned_payload[field] = int(value)
            continue

        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            errors[field] = "Value must be numeric."
            continue

        low, high = ranges[field]
        if not low <= numeric_value <= high:
            errors[field] = f"Value must be between {low} and {high}."
            continue
        cleaned_payload[field] = numeric_value

    return ValidationResult(
        is_valid=not errors,
        cleaned_payload=cleaned_payload,
        errors=errors,
    )
