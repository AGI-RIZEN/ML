from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

SAMPLE_TRANSACTION = {
    "Time": 40000,
    **{f"V{i}": 0.1 * i for i in range(1, 29)},
    "Amount": 125.50,
}


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "model_version" in body


def test_predict_endpoint_returns_valid_response():
    response = client.post("/predict", json=SAMPLE_TRANSACTION)
    assert response.status_code == 200
    body = response.json()

    assert 0.0 <= body["fraud_score"] <= 1.0
    assert body["risk_level"] in ("low", "medium", "high")
    assert isinstance(body["is_flagged"], bool)
    assert isinstance(body["top_contributing_factors"], list)


def test_predict_endpoint_rejects_missing_fields():
    incomplete = {"Time": 1000, "Amount": 50.0}  # missing V1..V28
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_predict_endpoint_rejects_negative_amount():
    bad_tx = dict(SAMPLE_TRANSACTION)
    bad_tx["Amount"] = -10.0
    response = client.post("/predict", json=bad_tx)
    assert response.status_code == 422


def test_predict_batch_endpoint():
    response = client.post("/predict/batch", json=[SAMPLE_TRANSACTION, SAMPLE_TRANSACTION])
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 2
    for result in body:
        assert 0.0 <= result["fraud_score"] <= 1.0


def test_feedback_endpoint_records_label():
    payload = {
        "transaction": SAMPLE_TRANSACTION,
        "predicted_score": 0.72,
        "reviewer_label": 1,
        "reviewer_notes": "Confirmed fraud after manual review",
    }
    response = client.post("/feedback", json=payload)
    assert response.status_code == 200
    assert response.json()["status"] == "recorded"


def test_root_endpoint_lists_routes():
    response = client.get("/")
    assert response.status_code == 200
    assert "/predict" in response.json()["endpoints"]
