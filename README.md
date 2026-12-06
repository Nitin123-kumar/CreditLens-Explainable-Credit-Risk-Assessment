# CreditLens — Explainable AI-Based Credit Risk Assessment System

## Project Overview

CreditLens is an end-to-end machine learning application designed to estimate loan default probability and classify applicants into High Risk and Low Risk categories.

The system uses XGBoost, probability calibration, threshold optimization and SHAP explainability to provide transparent credit risk predictions.

## Key Features

- Loan default probability prediction
- XGBoost classification
- Hyperparameter tuning using RandomizedSearchCV
- Sigmoid and Isotonic calibration comparison
- F1-score-based threshold optimization
- Explainable AI using SHAP
- FastAPI REST API
- Interactive frontend dashboard
- Backend input validation
- Initial subgroup fairness evaluation

## Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- SHAP
- FastAPI
- Uvicorn
- HTML, CSS and JavaScript
- Google Colab
- VS Code

## Final Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 93.35% |
| Precision | 94.27% |
| Recall | 73.72% |
| F1 Score | 82.74% |
| ROC-AUC | 94.79% |
| Average Precision | 90.15% |
| Brier Score | 0.052947 |
| Log Loss | 0.187069 |

## Model Configuration

- Algorithm: XGBoost
- Calibration method: Isotonic Regression
- Optimized decision threshold: Approximately 41.54%
- Training split: 60%
- Validation split: 20%
- Testing split: 20%
- Holdout evaluation records: 6,305

## System Architecture

Loan Application → FastAPI → Data Preprocessing → XGBoost → Probability Calibration → Threshold Optimization → Risk Classification → SHAP Explanation → Frontend Dashboard

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| / | GET | Frontend dashboard |
| /health | GET | Server health |
| /predict | POST | Credit risk prediction |
| /explain | POST | Prediction with SHAP explanation |
| /docs | GET | Swagger API documentation |

## Installation and Execution

Create a Python 3.12 virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The following model artifacts must be generated or obtained separately and placed in the project root:

- credit_risk_model_v2_portable.pkl
- optimized_threshold_v2.pkl
- shap_reference_v2.pkl

Start the application:

```bash
python -m uvicorn main:app --reload
```

Open the application at http://127.0.0.1:8000/

## Project Limitations

This application is an academic research prototype. It is not intended for real-world automated lending decisions. External validation, additional fairness testing, probability reliability assessment and production security testing are required.

The reported performance metrics are based on a separate holdout split of the previously explored dataset.

## Author

M Nitinkumar

M.Tech — Artificial Intelligence

Presidency University, Bengaluru