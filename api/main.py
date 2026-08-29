"""
Real-time fraud detection API.

Endpoints:
  GET  /health          - liveness/readiness + model version
  POST /predict          - score a single transaction, return risk + SHAP explanation
  POST /predict/batch     - score a list of transactions
  POST /feedback          - log a reviewer's confirmed label for future retraining
"""
import csv
import logging
import os
from datetime import datetime, timezone
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from api.model_loader import get_model_bundle
from api.schemas import (
    FeedbackRequest,
    HealthResponse,
    PredictionResponse,
    TransactionRequest,
)
from src.explain import FraudExplainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fraud-api")

app = FastAPI(
    title="Transaction Fraud Detection API",
    description="Real-time ML-based fraud scoring with SHAP explainability.",
    version="1.0.0",
)

PREDICTION_LOG_PATH = os.path.join("data", "prediction_log.csv")
FEEDBACK_LOG_PATH = os.path.join("data", "feedback_log.csv")

RISK_THRESHOLDS = {"low": 0.3, "medium": 0.7}  # >= medium threshold => "high"

_explainer: FraudExplainer = None


def get_explainer() -> FraudExplainer:
    global _explainer
    if _explainer is None:
        from src.explain import load_explainer
        _explainer = load_explainer()
    return _explainer


def classify_risk(score: float) -> str:
    if score < RISK_THRESHOLDS["low"]:
        return "low"
    elif score < RISK_THRESHOLDS["medium"]:
        return "medium"
    return "high"


def log_prediction(transaction: dict, score: float, risk: str) -> None:
    os.makedirs(os.path.dirname(PREDICTION_LOG_PATH), exist_ok=True)
    file_exists = os.path.exists(PREDICTION_LOG_PATH)
    with open(PREDICTION_LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "fraud_score", "risk_level", "amount"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(), score, risk, transaction.get("Amount")
        ])


@app.get("/health", response_model=HealthResponse)
def health():
    try:
        bundle = get_model_bundle()
        return HealthResponse(status="ok", model_version=bundle.version)
    except FileNotFoundError as e:
        return JSONResponse(status_code=503, content={"status": "model_not_loaded", "detail": str(e)})


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionRequest):
    try:
        bundle = get_model_bundle()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    tx_dict = transaction.model_dump()
    features = bundle.transform(tx_dict)

    score = float(bundle.model.predict_proba(features)[:, 1][0])
    risk = classify_risk(score)

    try:
        explainer = get_explainer()
        top_factors = explainer.top_factors(features, top_n=5)
    except Exception as e:
        logger.warning(f"Explainability step failed, returning prediction without it: {e}")
        top_factors = []

    log_prediction(tx_dict, score, risk)

    return PredictionResponse(
        fraud_score=round(score, 4),
        risk_level=risk,
        is_flagged=risk in ("medium", "high"),
        top_contributing_factors=top_factors,
        model_version=bundle.version,
    )


@app.post("/predict/batch", response_model=List[PredictionResponse])
def predict_batch(transactions: List[TransactionRequest]):
    return [predict(tx) for tx in transactions]


@app.post("/feedback")
def submit_feedback(feedback: FeedbackRequest):
    """Captures reviewer-confirmed labels as labeled data for future retraining,
    per step 9 of the process flow in the architecture doc."""
    os.makedirs(os.path.dirname(FEEDBACK_LOG_PATH), exist_ok=True)
    file_exists = os.path.exists(FEEDBACK_LOG_PATH)
    with open(FEEDBACK_LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "predicted_score", "reviewer_label", "reviewer_notes"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            feedback.predicted_score,
            feedback.reviewer_label,
            feedback.reviewer_notes or "",
        ])
    return {"status": "recorded"}


@app.get("/")
def root():
    return {
        "service": "Transaction Fraud Detection API",
        "docs": "/docs",
        "endpoints": ["/health", "/predict", "/predict/batch", "/feedback"],
    }
