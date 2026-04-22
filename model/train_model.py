from __future__ import annotations

import json
import pickle
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.manifold import TSNE
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample

from utils.preprocessing import FeatureEngineer, OutlierClipper, RAW_FEATURES, get_model_features


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "Loan_Prediction.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
EDA_DIR = ARTIFACTS_DIR / "eda"
RANDOM_STATE = 42


def load_and_merge_datasets() -> tuple[pd.DataFrame, dict]:
    """Create an ingestion layer that imports and merges profile and finance views."""
    source_df = pd.read_csv(DATA_PATH).copy()
    source_df.insert(0, "application_id", np.arange(1, len(source_df) + 1))

    profile_df = source_df[["application_id", "age", "existing_loan", "criminal_record", "loan_approved"]].copy()
    finance_df = source_df[["application_id", "income", "assets", "credit_score", "debt_to_income_ratio"]].copy()

    merged_df = profile_df.merge(finance_df, on="application_id", how="inner", validate="one_to_one")
    merged_df = merged_df[["application_id", *RAW_FEATURES, "loan_approved"]]
    ingestion_summary = {
        "sources": ["profile_view", "finance_view"],
        "merge_key": "application_id",
        "rows_after_merge": int(merged_df.shape[0]),
        "columns_after_merge": int(merged_df.shape[1]),
    }
    return merged_df, ingestion_summary


def save_eda_outputs(df: pd.DataFrame) -> dict:
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    numeric_columns = [
        "age",
        "income",
        "assets",
        "credit_score",
        "debt_to_income_ratio",
    ]

    summary = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "missing_values": df.isna().sum().to_dict(),
        "target_distribution": df["loan_approved"].value_counts().sort_index().to_dict(),
        "descriptive_statistics": df[numeric_columns].describe().round(2).to_dict(),
        "numpy_snapshot": {
            "feature_matrix_ndim": int(df[RAW_FEATURES].to_numpy().ndim),
            "feature_matrix_shape": list(df[RAW_FEATURES].to_numpy().shape),
            "target_tail_using_negative_indexing": df["loan_approved"].to_numpy()[-10:].tolist(),
        },
    }

    numeric_matrix = df[numeric_columns].to_numpy(dtype=float)
    feature_means = np.round(np.mean(numeric_matrix, axis=0), 2).tolist()
    feature_std = np.round(np.std(numeric_matrix, axis=0), 2).tolist()
    summary["vectorized_operations"] = {
        "feature_means": dict(zip(numeric_columns, feature_means)),
        "feature_std": dict(zip(numeric_columns, feature_std)),
    }

    (EDA_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for idx, column in enumerate(numeric_columns):
        axes[idx].hist(df[column], bins=30, color="#1f7a4c", alpha=0.85, edgecolor="white")
        axes[idx].set_title(f"{column} distribution")
        axes[idx].set_xlabel(column)
        axes[idx].set_ylabel("Frequency")
    axes[-1].bar(["Rejected", "Approved"], df["loan_approved"].value_counts().sort_index().tolist(), color=["#b6453a", "#1f7a4c"])
    axes[-1].set_title("Target distribution")
    axes[-1].set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "eda_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    correlation = df[numeric_columns + ["loan_approved"]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(correlation, cmap="YlGn", aspect="auto")
    ax.set_xticks(range(len(correlation.columns)))
    ax.set_xticklabels(correlation.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(correlation.index)))
    ax.set_yticklabels(correlation.index)
    for i in range(len(correlation.index)):
        for j in range(len(correlation.columns)):
            ax.text(j, i, f"{correlation.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "correlation_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    sample_size = min(len(df), 1200)
    sample_df = df.sample(n=sample_size, random_state=RANDOM_STATE) if len(df) > sample_size else df.copy()
    tsne_input = sample_df[numeric_columns].to_numpy(dtype=float)
    tsne_input = (tsne_input - np.mean(tsne_input, axis=0)) / np.maximum(np.std(tsne_input, axis=0), 1e-9)
    tsne = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        random_state=RANDOM_STATE,
        perplexity=min(30, max(5, sample_size // 20)),
    )
    tsne_embedding = tsne.fit_transform(tsne_input)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        tsne_embedding[:, 0],
        tsne_embedding[:, 1],
        c=sample_df["loan_approved"].to_numpy(),
        cmap="viridis",
        alpha=0.75,
        s=22,
    )
    ax.set_title("t-SNE projection of applicant feature space")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    legend = ax.legend(*scatter.legend_elements(), title="loan_approved", loc="best")
    ax.add_artist(legend)
    fig.tight_layout()
    fig.savefig(EDA_DIR / "tsne_projection.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary["dimensionality_reduction_preview"] = {
        "training_method": "PCA",
        "eda_projection": "t-SNE",
        "tsne_sample_size": int(sample_size),
    }

    return summary


def detect_outliers(df: pd.DataFrame) -> dict:
    outlier_summary = {}
    for column in ["age", "income", "assets", "credit_score", "debt_to_income_ratio"]:
        q1 = float(df[column].quantile(0.25))
        q3 = float(df[column].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - (1.5 * iqr)
        upper = q3 + (1.5 * iqr)
        mask = (df[column] < lower) | (df[column] > upper)
        outlier_summary[column] = {
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "outlier_count": int(mask.sum()),
        }
    return outlier_summary


def balance_training_data(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    # Balance the minority class before model selection so CV sees less skewed samples.
    train_df = X_train.copy()
    train_df["loan_approved"] = y_train.values

    majority = train_df[train_df["loan_approved"] == train_df["loan_approved"].mode()[0]]
    minority = train_df[train_df["loan_approved"] != train_df["loan_approved"].mode()[0]]

    minority_upsampled = resample(
        minority,
        replace=True,
        n_samples=len(majority),
        random_state=RANDOM_STATE,
    )

    balanced = pd.concat([majority, minority_upsampled], axis=0).sample(frac=1.0, random_state=RANDOM_STATE)
    y_balanced = balanced["loan_approved"].copy()
    X_balanced = balanced.drop(columns=["loan_approved"])
    return X_balanced, y_balanced


def get_tuning_sample(X_train: pd.DataFrame, y_train: pd.Series, max_rows: int = 4000) -> tuple[pd.DataFrame, pd.Series]:
    # Keep tuning cost manageable without losing class balance during sampling.
    if len(X_train) <= max_rows:
        return X_train, y_train

    X_sample, _, y_sample, _ = train_test_split(
        X_train,
        y_train,
        train_size=max_rows,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )
    return X_sample, y_sample


def build_preprocessor() -> Pipeline:
    feature_map = get_model_features()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = Pipeline(
        steps=[
            ("outlier_clipper", OutlierClipper()),
            ("feature_engineer", FeatureEngineer()),
            (
                "column_transformer",
                ColumnTransformer(
                    transformers=[
                        ("numeric", numeric_pipeline, feature_map["numeric"]),
                        ("categorical", categorical_pipeline, feature_map["categorical"]),
                    ]
                ),
            ),
        ]
    )
    return preprocessor


def build_models() -> dict:
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
            "params": {
                "classifier__C": [0.5, 1.5],
                "classifier__solver": ["lbfgs"],
            },
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            "params": {
                "classifier__n_estimators": [120, 200],
                "classifier__max_depth": [8, 12],
                "classifier__min_samples_leaf": [2],
            },
        },
        "Gradient Boosting": {
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "params": {
                "classifier__n_estimators": [80, 120],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [2],
            },
        },
    }


def build_pipeline(estimator) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, predictions)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
    }


def select_model(cv_summary: pd.DataFrame) -> str:
    best_row = cv_summary.sort_values(["roc_auc_mean", "f1_mean"], ascending=False).iloc[0]
    logistic_row = cv_summary.loc[cv_summary["model"] == "Logistic Regression"].iloc[0]
    if logistic_row["roc_auc_mean"] >= (best_row["roc_auc_mean"] - 0.01):
        return "Logistic Regression"
    return str(best_row["model"])


def compute_explainability(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> list:
    importance = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=8,
        random_state=42,
        scoring="roc_auc",
    )
    ranking = sorted(
        zip(RAW_FEATURES, importance.importances_mean),
        key=lambda item: item[1],
        reverse=True,
    )
    return [
        {"feature": feature, "importance": round(float(score), 4)}
        for feature, score in ranking
    ]


def main():
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    df, ingestion_summary = load_and_merge_datasets()
    eda_summary = save_eda_outputs(df)
    outlier_summary = detect_outliers(df)
    X = df[RAW_FEATURES]
    y = df["loan_approved"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    X_train_balanced, y_train_balanced = balance_training_data(X_train, y_train)
    X_tune, y_tune = get_tuning_sample(X_train_balanced, y_train_balanced)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = []
    tuned_models = {}
    test_metrics = {}

    for model_name, config in build_models().items():
        pipeline = build_pipeline(config["estimator"])
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=config["params"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_tune, y_tune)
        best_model = search.best_estimator_
        best_model.fit(X_train_balanced, y_train_balanced)
        tuned_models[model_name] = {
            "model": best_model,
            "best_params": search.best_params_,
            "best_cv_roc_auc": round(float(search.best_score_), 4),
        }
        predictions = best_model.predict(X_test)
        probabilities = best_model.predict_proba(X_test)[:, 1]
        cv_rows.append(
            {
                "model": model_name,
                "accuracy_mean": round(float(accuracy_score(y_test, predictions)), 4),
                "roc_auc_mean": round(float(roc_auc_score(y_test, probabilities)), 4),
                "precision_mean": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
                "recall_mean": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
                "f1_mean": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
                "best_cv_roc_auc": round(float(search.best_score_), 4),
            }
        )
        test_metrics[model_name] = evaluate_model(best_model, X_test, y_test)

    cv_summary = pd.DataFrame(cv_rows).sort_values("roc_auc_mean", ascending=False)
    selected_model_name = select_model(cv_summary)
    selected_model = tuned_models[selected_model_name]["model"]

    explainability = compute_explainability(selected_model, X_test, y_test)

    joblib.dump(selected_model, ARTIFACTS_DIR / "loan_risk_model.joblib")
    with (ARTIFACTS_DIR / "loan_risk_model.pkl").open("wb") as pickle_file:
        pickle.dump(selected_model, pickle_file)
    cv_summary.to_csv(ARTIFACTS_DIR / "model_comparison.csv", index=False)

    metadata = {
        "selected_model": selected_model_name,
        "project_lifecycle": [
            "Problem definition",
            "Data collection and ingestion",
            "EDA and vectorized inspection",
            "Preprocessing and feature engineering",
            "Model selection and tuning",
            "Model export",
            "Deployment and monitoring",
        ],
        "pipeline_integration": [
            "Cleaning",
            "Transformation",
            "Modeling",
            "Evaluation",
            "Export",
        ],
        "documentation_assets": [
            "README.md",
            "model/train_model.py",
            "templates/admin.html",
        ],
        "ingestion_summary": ingestion_summary,
        "dataset_shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "class_distribution": df["loan_approved"].value_counts().sort_index().to_dict(),
        "balanced_training_distribution": pd.Series(y_train_balanced).value_counts().sort_index().to_dict(),
        "eda_summary": eda_summary,
        "outlier_summary": outlier_summary,
        "cross_validation_metrics": cv_rows,
        "best_hyperparameters": {name: config["best_params"] for name, config in tuned_models.items()},
        "test_metrics": test_metrics,
        "model_exports": [
            "artifacts/loan_risk_model.joblib",
            "artifacts/loan_risk_model.pkl",
        ],
        "robust_evaluation_metrics": [
            "accuracy",
            "balanced_accuracy",
            "roc_auc",
            "precision",
            "recall",
            "f1",
        ],
        "explainability": explainability,
    }

    (ARTIFACTS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"Selected model: {selected_model_name}")
    print(cv_summary.to_string(index=False))
    print(json.dumps(metadata["test_metrics"][selected_model_name], indent=2))


if __name__ == "__main__":
    main()
