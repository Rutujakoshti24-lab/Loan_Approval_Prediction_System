"""Automated tests for the multi-algorithm Loan Approval Prediction System."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app, registry  # noqa: E402


GOOD_APPLICANT = {
    "no_of_dependents": 2,
    "education": 1,
    "self_employed": 0,
    "income_annum": 6500000,
    "loan_amount": 15000000,
    "loan_term": 10,
    "cibil_score": 780,
    "residential_assets_value": 4000000,
    "commercial_assets_value": 2500000,
    "luxury_assets_value": 8000000,
    "bank_asset_value": 5000000,
}

REJECT_APPLICANT = {
    "no_of_dependents": 4,
    "education": 0,
    "self_employed": 1,
    "income_annum": 2000000,
    "loan_amount": 18000000,
    "loan_term": 20,
    "cibil_score": 410,
    "residential_assets_value": 500000,
    "commercial_assets_value": 0,
    "luxury_assets_value": 0,
    "bank_asset_value": 100000,
}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_at_least_three_models_loaded():
    assert len(registry.models) >= 3
    assert "xgboost" in registry.models
    assert "hist_gradient_boosting" in registry.models
    assert "random_forest" in registry.models
    assert "logistic_regression" in registry.models


def test_home_route(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "XGBoost Classifier" in html
    assert "Random Forest Classifier" in html
    assert "Logistic Regression" in html


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["models_loaded"] == 4
    assert data["recommended_model"] == "xgboost"


def test_api_models_endpoint(client):
    resp = client.get("/api/models")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["recommended_model"] == "xgboost"
    assert len(data["models"]) == 4
    for model_info in data["models"]:
        assert "metrics" in model_info
        assert model_info["metrics"]["roc_auc"] > 0.9


def test_predict_ensemble_approved_json(client):
    resp = client.post("/predict", json={**GOOD_APPLICANT, "model": "ensemble"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "Approved"
    assert data["active_model"] == "ensemble"
    assert data["recommended_model"] == "xgboost"
    assert len(data["model_results"]) == 4
    assert data["ensemble"]["approved_votes"] == 4


def test_predict_ensemble_rejected_form(client):
    resp = client.post("/predict", data={**REJECT_APPLICANT, "model": "ensemble"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "Rejected"
    assert data["ensemble"]["approved_votes"] == 0


@pytest.mark.parametrize(
    "model_id",
    ["xgboost", "hist_gradient_boosting", "random_forest", "logistic_regression"],
)
def test_predict_individual_models(client, model_id):
    resp = client.post("/predict", json={**GOOD_APPLICANT, "model": model_id})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["active_model"] == model_id
    assert data["status"] == "Approved"
    assert 0.5 <= data["probability"] <= 1.0


def test_predict_validation_errors(client):
    bad_payload = {**GOOD_APPLICANT, "cibil_score": 999}
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 400
    assert "CIBIL score" in resp.get_json()["error"]

    bad_income = {**GOOD_APPLICANT, "income_annum": 0}
    resp2 = client.post("/predict", json=bad_income)
    assert resp2.status_code == 400
    assert "Annual income" in resp2.get_json()["error"]
