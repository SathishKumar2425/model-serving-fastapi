"""
A small FastAPI service around the churn model.

Endpoints
  GET  /health   - liveness plus whether the model loaded
  POST /predict  - one customer record in, churn probability out

Run it:  uvicorn app:app --reload
Docs:    http://127.0.0.1:8000/docs
"""

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).parent / "model.joblib"

app = FastAPI(title="Churn Prediction API", version="0.1.0")

if not MODEL_PATH.exists():
    raise RuntimeError("model.joblib not found - run `python train.py` first")

_artifact = joblib.load(MODEL_PATH)
_pipeline = _artifact["pipeline"]
_FEATURES = _artifact["features"]


class Customer(BaseModel):
    """One customer record. Field names and types match the training data."""

    gender: str = Field(examples=["Female"])
    SeniorCitizen: int = Field(ge=0, le=1, examples=[0])
    Partner: str = Field(examples=["Yes"])
    Dependents: str = Field(examples=["No"])
    tenure: int = Field(ge=0, examples=[12])
    PhoneService: str = Field(examples=["Yes"])
    MultipleLines: str = Field(examples=["No"])
    InternetService: str = Field(examples=["Fiber optic"])
    OnlineSecurity: str = Field(examples=["No"])
    OnlineBackup: str = Field(examples=["Yes"])
    DeviceProtection: str = Field(examples=["No"])
    TechSupport: str = Field(examples=["No"])
    StreamingTV: str = Field(examples=["Yes"])
    StreamingMovies: str = Field(examples=["No"])
    Contract: str = Field(examples=["Month-to-month"])
    PaperlessBilling: str = Field(examples=["Yes"])
    PaymentMethod: str = Field(examples=["Electronic check"])
    MonthlyCharges: float = Field(ge=0, examples=[70.35])
    TotalCharges: float = Field(ge=0, examples=[840.5])


class Prediction(BaseModel):
    churn_probability: float
    churn_prediction: bool


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _pipeline is not None, "features": len(_FEATURES)}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    row = pd.DataFrame([customer.model_dump()])[_FEATURES]
    try:
        proba = float(_pipeline.predict_proba(row)[0, 1])
    except Exception as exc:  # a malformed record should be a 400, not a 500
        raise HTTPException(status_code=400, detail=f"could not score record: {exc}") from exc
    return Prediction(churn_probability=round(proba, 4), churn_prediction=proba >= 0.5)
