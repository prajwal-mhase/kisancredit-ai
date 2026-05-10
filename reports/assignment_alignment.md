# Assignment 8 Alignment Report

## Title
Assignment based on End-to-End Data Science Project Pipeline Execution

## How This Project Matches the Assignment
- Data collection and ingestion are handled by loading the CSV dataset with Pandas.
- EDA is generated automatically with descriptive statistics, NumPy shape checks, and saved visualizations.
- Preprocessing covers missing-value handling, outlier clipping, class-imbalance handling, categorical encoding, scaling, and PCA.
- Model selection compares Logistic Regression, Random Forest, and Gradient Boosting using 5-fold stratified cross-validation and hyperparameter tuning.
- The best governed production model is exported using Joblib for downstream use.
- Documentation and code comments make the project reproducible and easier to maintain.

## Saved Outputs
- Selected model: Logistic Regression
- PCA explained variance: 0.9561
- EDA summary: `artifacts/eda/dataset_summary.json`
- EDA charts: `artifacts/eda/eda_overview.png`, `artifacts/eda/correlation_matrix.png`
- Model comparison: `artifacts/model_comparison.csv`
- Final model: `artifacts/loan_risk_model.joblib`

## Key Assignment Concepts Covered
- Project life cycle
- Pipeline integration
- Vectorized NumPy inspection
- Robust evaluation beyond accuracy
- Model export for production