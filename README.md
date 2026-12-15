# Serving a Model with FastAPI

Turning a trained scikit-learn model into an HTTP endpoint: request schema, validation, error handling, a smoke test, and a measured latency number. A small, honest example of the engineering around a model rather than the model itself.

## Overview

- **Model:** logistic regression predicting customer churn (IBM Telco dataset, 7,043 customers, 19 features). Holdout ROC-AUC **0.8467**.
- **Service:** FastAPI app with `GET /health` and `POST /predict`, Pydantic request/response models, automatic OpenAPI docs at `/docs`
- **Split of concerns:** `train.py` produces `model.joblib`; `app.py` only loads and serves it. Training is slow and rare, serving is fast and constant.

## API

`POST /predict` takes one customer record and returns a probability and a thresholded decision:

```json
{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
  "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 70.35, "TotalCharges": 840.5
}
```

```json
{"churn_probability": 0.5974, "churn_prediction": true}
```

`GET /health` returns `{"status": "ok", "model_loaded": true, "features": 19}`.

## Results (real run)

- Holdout ROC-AUC: **0.8467** (1,761 held-out customers, seed 42)
- Smoke tests: 4/4 passed - health, a valid prediction, a rejected invalid payload (422), and an unseen category value handled without a crash
- Latency, 500 sequential requests through FastAPI's in-process test client: **mean 4.24 ms, p50 4.04 ms, p95 5.27 ms, max 22.99 ms**
- Also verified against a real server (`uvicorn app:app`): `/health` and `/predict` both returned correct responses over HTTP

## What the code actually demonstrates

1. **Validation at the edge.** Pydantic enforces types and ranges (`tenure: int = Field(ge=0)`). A negative tenure returns 422 before the model ever sees the record.
2. **Unknown categories do not crash the service.** `OneHotEncoder(handle_unknown="ignore")` means a `PaymentMethod` value the model never saw still scores. The test suite checks this explicitly, because it is the most common way a tabular model breaks in production.
3. **Failures map to the right status code.** Scoring errors become a 400 with a message, not a bare 500.
4. **The model artifact is versioned by retraining, not by editing the API.** `train.py` writes `model.joblib`; the app refuses to start if it is missing.
5. **A decision threshold lives in the API**, currently 0.5. A real deployment sets it from the cost of a false positive versus a false negative, not from a default.

## Run it

```bash
pip install -r requirements.txt
python train.py          # writes model.joblib
python test_app.py       # 4 checks + latency numbers
uvicorn app:app --reload # serve at http://127.0.0.1:8000/docs
```

## Repo structure

```
train.py                      # trains and saves model.joblib
app.py                        # FastAPI app: /health, /predict
test_app.py                   # smoke tests + latency measurement
Telco-Customer-Churn.csv      # dataset (IBM sample data)
STUDY_NOTES.md                # interview questions to answer about this code
requirements.txt
```

`model.joblib` is not committed - regenerate it with `python train.py`.

## Honest limitations

- **Not production.** No authentication, no rate limiting, no request logging, no metrics, no model versioning beyond retraining, and a single process with the model in memory.
- **No batching.** Each request scores one row. Throughput would improve with batch endpoints or a queue, at the cost of latency per record.
- **Latency measured in-process.** `TestClient` skips network and serialization overhead, so real HTTP latency is higher - the numbers show the model's share of the cost, not the whole path.
- **No drift or input monitoring.** A service that silently receives different data than it was trained on looks healthy and predicts badly.
- The threshold is a fixed 0.5 rather than a cost-optimised value.
