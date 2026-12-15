"""
Smoke test and latency check for the API, without starting a server.

FastAPI's TestClient runs the app in-process, so this file is both the test
suite and the honest performance measurement for the README.

Run:  python test_app.py
"""

import statistics
import time

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

SAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 70.35, "TotalCharges": 840.5,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_probability():
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["churn_prediction"], bool)


def test_predict_rejects_bad_payload():
    bad = dict(SAMPLE, tenure=-5)  # violates ge=0
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_handles_unseen_category():
    """An unseen value must not crash - OneHotEncoder(handle_unknown='ignore')."""
    weird = dict(SAMPLE, PaymentMethod="Crypto")
    r = client.post("/predict", json=weird)
    assert r.status_code == 200


def latency_check(n=500):
    client.post("/predict", json=SAMPLE)  # warm up
    timings = []
    for _ in range(n):
        t0 = time.perf_counter()
        client.post("/predict", json=SAMPLE)
        timings.append((time.perf_counter() - t0) * 1000)
    timings.sort()
    print(f"\n{n} sequential requests through TestClient:")
    print(f"  mean   {statistics.mean(timings):.2f} ms")
    print(f"  p50    {timings[len(timings) // 2]:.2f} ms")
    print(f"  p95    {timings[int(len(timings) * 0.95)]:.2f} ms")
    print(f"  max    {timings[-1]:.2f} ms")


if __name__ == "__main__":
    test_health()
    test_predict_returns_probability()
    test_predict_rejects_bad_payload()
    test_predict_handles_unseen_category()
    print("All 4 checks passed.")
    latency_check()
