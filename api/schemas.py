from typing import List, Optional

from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    Time: float = Field(..., description="Seconds elapsed since the first transaction in the dataset")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0, description="Transaction amount")


class ContributingFactor(BaseModel):
    feature: str
    value: float
    shap_contribution: float
    direction: str


class PredictionResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    fraud_score: float
    risk_level: str
    is_flagged: bool
    top_contributing_factors: List[ContributingFactor]
    model_version: str


class FeedbackRequest(BaseModel):
    transaction: TransactionRequest
    predicted_score: float
    reviewer_label: int = Field(..., ge=0, le=1, description="0 = confirmed legit, 1 = confirmed fraud")
    reviewer_notes: Optional[str] = None


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model_version: str
