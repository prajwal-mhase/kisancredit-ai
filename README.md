# Credit AI - Data Science Project

## 1. Assignment Overview
This project is aligned to **Applied Data Science Laboratory - Practical No. 08: Assignment based on End-to-End Data Science Project Pipeline Execution** from `ADS_Lab_Ass_08.pdf`.

The assignment asks for a complete project life cycle covering:
- data collection and ingestion
- exploratory data analysis
- preprocessing and feature engineering
- dimensionality reduction
- model comparison with cross-validation
- hyperparameter tuning
- model export
- documentation for reproducibility

Credit AI uses the provided loan dataset to demonstrate that full pipeline in a single reproducible project.

## 2. What This Project Covers
- **Data Collection & Ingestion:** imports the source CSV with Pandas, creates profile and finance views, and merges them on `application_id`.
- **Exploratory Data Analysis (EDA):** generates descriptive statistics, NumPy-based summaries, target-distribution checks, histograms, a correlation matrix, and a t-SNE projection plot.
- **Preprocessing:** handles missing values with imputers, clips outliers using IQR logic, manages class imbalance through resampling, and standardizes features.
- **Feature Engineering:** creates finance-oriented features such as `total_income`, `emi`, `debt_to_income`, and `balance_income`, then applies PCA for production dimensionality reduction.
- **Model Selection:** compares Logistic Regression, Random Forest, and Gradient Boosting with Stratified Cross-Validation.
- **Hyperparameter Tuning:** performs grid search on each candidate model.
- **Robust Evaluation:** reports accuracy, balanced accuracy, ROC-AUC, precision, recall, and F1-score.
- **Model Export:** saves the production-ready model with both `joblib` and `pickle`.
- **Deployment showcase:** includes a Flask app, dashboard, and Docker support as an extended professional layer.

## 3. Folder Structure
```text
Credit-ai/
|-- app.py
|-- artifacts/
|   |-- loan_risk_model.joblib
|   |-- loan_risk_model.pkl
|   |-- model_comparison.csv
|   `-- model_metadata.json
|-- data/
|   `-- Loan_Prediction.csv
|-- model/
|   `-- train_model.py
|-- run_pipeline.py
|-- public/
|   `-- static/
|       |-- css/
|       |   `-- style.css
|       `-- js/
|           `-- app.js
|-- templates/
|   `-- index.html
|-- utils/
|   |-- predictor.py
|   `-- preprocessing.py
|-- .dockerignore
|-- Dockerfile
|-- requirements.txt
`-- README.md
```

## 4. End-to-End Pipeline Flow
```text
Loan_Prediction.csv
    -> Pandas ingestion + merge
    -> EDA + NumPy inspection + saved plots
    -> missing-value handling + outlier analysis + class balancing
    -> feature engineering
    -> class imbalance handling
    -> scaling + encoding + PCA / t-SNE analysis
    -> model training + hyperparameter tuning
    -> evaluation + comparison
    -> Joblib + Pickle export
    -> Flask inference app
```

## 5. Machine Learning Workflow
1. Load `data/Loan_Prediction.csv`, create separate profile and finance views, and merge them with Pandas.
2. Generate EDA outputs:
   - dataset summary JSON
   - distribution plots
   - correlation matrix
   - t-SNE projection plot
   - NumPy shape and negative-indexing examples
   - vectorized mean and standard-deviation summaries
3. Create engineered features:
   - `total_income`
   - `estimated_loan_amount`
   - `emi`
   - `debt_to_income`
   - `balance_income`
   - `asset_to_income_ratio`
   - `credit_income_interaction`
4. Create encoded categorical bands:
   - `age_group`
   - `credit_band`
   - `asset_tier`
5. Preprocess with:
   - `SimpleImputer`
   - `OutlierClipper`
   - `StandardScaler`
   - `OneHotEncoder`
   - `PCA(n_components=0.95)`
6. Handle class imbalance through balanced training resampling.
7. Train and compare:
   - Logistic Regression
   - Random Forest
   - Gradient Boosting
8. Tune hyperparameters with `GridSearchCV`.
9. Evaluate using:
   - Accuracy
   - Balanced Accuracy
   - ROC-AUC
   - Precision
   - Recall
   - F1-score
10. Save the selected model and metadata in `artifacts/`.
   - `loan_risk_model.joblib`
   - `loan_risk_model.pkl`

### Model Comparison Summary

| Model | CV Accuracy | CV ROC-AUC | CV Precision | CV Recall | CV F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9677 | 0.9974 | 0.7863 | 0.9822 | 0.8734 |
| Random Forest | 0.9814 | 0.9987 | 0.8754 | 0.9751 | 0.9226 |
| Gradient Boosting | 0.9810 | 0.9992 | 0.8634 | 0.9893 | 0.9221 |

The deployment API uses Logistic Regression as the primary production model because it offers strong performance with simpler explainability, which fits the assignment's emphasis on a documented, maintainable end-to-end solution.

## 6. Assignment Deliverables Mapping
- **Project life cycle:** the code covers problem framing, ingestion, EDA, preprocessing, modeling, export, deployment, and monitoring.
- **Pipeline integration:** implemented through the Scikit-Learn preprocessing and modeling pipeline from cleaning to export.
- **Documentation:** this `README.md`, inline code comments, and the admin panel explanations make the solution reproducible.
- **Vectorized operations:** NumPy is used for shape inspection, negative indexing, and vectorized summary statistics.
- **Robust evaluation:** includes balanced accuracy, ROC-AUC, precision, recall, and F1 beyond simple accuracy.
- **Model export:** final trained model is saved using both Joblib and Pickle.

## 7. Single-Script Execution
The assignment mentions using a single script or notebook for the complete pipeline. Use:

```bash
python run_pipeline.py
```

This executes the full flow from ingestion to model export.

## 8. API Usage
### `POST /predict`
Request body:
```json
{
  "age": 42,
  "income": 85000,
  "assets": 300000,
  "credit_score": 720,
  "debt_to_income_ratio": 0.28,
  "existing_loan": 0,
  "criminal_record": 0
}
```

Response body:
```json
{
  "status": "success",
  "prediction": {
    "approval_probability": 0.8123,
    "risk_probability": 0.1877,
    "risk_category": "Low",
    "recommended_action": "Eligible for streamlined review.",
    "model_name": "Logistic Regression",
    "top_risk_drivers": [
      {
        "feature": "credit_score",
        "importance": 0.1532
      }
    ]
  }
}
```

## 9. Setup Instructions
### Local
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
python app.py
```

Open `http://127.0.0.1:5000`.

### Local on Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python .\run_pipeline.py
python .\app.py
```

If you only want to launch the already-trained project included in this folder, you can skip the retraining step and run `python .\app.py`.

### Docker
```bash
docker build -t Credit-ai .
docker run -p 5000:5000 Credit-ai
```

### Vercel
The repository includes `vercel.json`, `.python-version`, and a supported Flask `app.py` entry point.
Deploy with the Vercel CLI or connect the repository in the Vercel dashboard:

```bash
vercel login
vercel deploy --prod
```

Vercel serves the frontend assets from `public/static/` and installs the pinned packages from `requirements.txt`.

## 10. Important Outputs
- `artifacts/eda/dataset_summary.json`
- `artifacts/eda/eda_overview.png`
- `artifacts/eda/correlation_matrix.png`
- `artifacts/eda/tsne_projection.png`
- `artifacts/model_comparison.csv`
- `artifacts/model_metadata.json`
- `artifacts/loan_risk_model.joblib`
- `artifacts/loan_risk_model.pkl`

## 11. Screenshots
- Main dashboard: sidebar with assignment-aligned architecture and model stats.
- Prediction state: approval and risk progress bars, recommendation summary, and explainability drivers.
- EDA outputs: histogram dashboard and correlation heatmap saved under `artifacts/eda/`.

## 12. Deployment Guide
- Build the image with the provided `Dockerfile`.
- Push the image to a registry if needed.
- For Vercel, deploy the repository root with `vercel deploy --prod`.
- Run behind a reverse proxy or a managed container service.
- Set health checks against `GET /health`.
- Retrain the model by rerunning `python run_pipeline.py` whenever the dataset changes.

## 13. Notes on Scalability and Reliability
- Shared preprocessing code keeps training and inference aligned.
- Input validation protects the API from malformed requests.
- Artifacts and metadata are stored separately for easier replacement and auditing.
- The admin panel surfaces backend data, processing stages, documentation assets, exports, and recent prediction monitoring.
- The app is ready for container deployment with Gunicorn.
