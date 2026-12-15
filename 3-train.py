"""
Train the churn model and save it for the API.

Kept separate from the API on purpose: training is slow and happens rarely,
serving is fast and happens constantly. The API only loads the artifact.

Run:  python train.py
"""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "Telco-Customer-Churn.csv"
MODEL_PATH = "model.joblib"
SEED = 42

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path).drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    y = (df["Churn"] == "Yes").astype(int)
    return df.drop(columns=["Churn"]), y


def build_pipeline(categorical):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prep", pre), ("model", LogisticRegression(max_iter=1000, random_state=SEED))])


def main():
    X, y = load_data()
    categorical = [c for c in X.columns if c not in NUMERIC]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    pipe = build_pipeline(categorical).fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
    print(f"Holdout ROC-AUC: {auc:.4f}  (train {len(y_tr)}, test {len(y_te)})")

    # Ship a model refit on all the data - the holdout above is the honest
    # estimate of how it performs, the deployed model may use everything.
    final = build_pipeline(categorical).fit(X, y)
    joblib.dump({"pipeline": final, "features": list(X.columns), "categorical": categorical}, MODEL_PATH)
    print(f"Saved {MODEL_PATH} (trained on all {len(y)} rows)")


if __name__ == "__main__":
    main()
