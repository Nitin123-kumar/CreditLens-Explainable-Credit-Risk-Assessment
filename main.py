from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator
from typing import Literal
import pandas as pd
import joblib
from contextlib import asynccontextmanager
from shap_utils import explain_prediction
from fastapi.staticfiles import StaticFiles


ml_model = {}


# Load ML model, threshold and SHAP reference
@asynccontextmanager
async def lifespan(app: FastAPI):

    ml_model["model"] = joblib.load(
        "credit_risk_model_v2_portable.pkl"
    )

    ml_model["threshold"] = joblib.load(
        "optimized_threshold_v2.pkl"
    )

    ml_model["shap_reference"] = joblib.load(
        "shap_reference_v2.pkl"
    )

    yield

    ml_model.clear()


# Initialize FastAPI application
app = FastAPI(
    title="Explainable Credit Risk Assessment System",
    version="1.0",
    lifespan=lifespan
)


# Input validation model
class LoanApplication(BaseModel):

    person_age: int = Field(ge=18, le=100)

    person_income: float = Field(gt=0)

    person_home_ownership: Literal[
        "RENT", "OWN", "MORTGAGE", "OTHER"
    ]

    person_emp_length: float = Field(ge=0, le=60)

    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION"
    ]

    loan_grade: Literal[
        "A", "B", "C", "D", "E", "F", "G"
    ]

    loan_amnt: float = Field(gt=0)

    loan_int_rate: float = Field(ge=0, le=100)

    loan_percent_income: float = Field(ge=0)

    cb_person_default_on_file: Literal["Y", "N"]

    cb_person_cred_hist_length: int = Field(ge=0)


    @model_validator(mode="after")
    def validate_application(self):

        if self.person_emp_length > self.person_age:
            raise ValueError(
                "Employment length cannot exceed age"
            )

        if self.cb_person_cred_hist_length > self.person_age:
            raise ValueError(
                "Credit history length cannot exceed age"
            )

        expected_ratio = (
            self.loan_amnt / self.person_income
        )

        if abs(self.loan_percent_income - expected_ratio) > 0.01:
            raise ValueError(
                "Loan-to-income ratio is incorrect"
            )

        return self


# Home endpoint
@app.get("/health")
def home():
    return {
        "message": "Credit Risk Assessment API is running"
    }


# Credit risk prediction endpoint
@app.post("/predict")
def predict(data: LoanApplication):

    input_df = pd.DataFrame([data.model_dump()])

    probability = float(
        ml_model["model"].predict_proba(input_df)[0, 1]
    )

    threshold = float(ml_model["threshold"])

    prediction = int(probability >= threshold)

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": threshold,
        "Result": "High Risk" if prediction == 1 else "Low Risk"
    }


# SHAP explainability endpoint
@app.post("/explain")
def explain(data: LoanApplication):

    input_df = pd.DataFrame([data.model_dump()])

    probability = float(
        ml_model["model"].predict_proba(input_df)[0, 1]
    )

    threshold = float(ml_model["threshold"])

    prediction = int(probability >= threshold)

    try:

        explanation = explain_prediction(
            ml_model["model"],
            input_df,
            ml_model["shap_reference"]
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": threshold,
        "Result": "High Risk" if prediction == 1 else "Low Risk",
        "explanation": explanation
    }

app.mount("/", StaticFiles(directory="static", html=True), name="static")