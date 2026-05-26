import pytest
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client

def test_health(client):
    """Test endpoint GET /health"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert "model_version" in data

def test_predict_valid(client):
    """Test endpoint POST /v1/predict con datos válidos"""
    payload = {
        "age": 35,
        "income": 75000,
        "credit_score": 720,
        "education": "bachelor",
        "employment_type": "full_time"
    }
    response = client.post("/v1/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] in [0, 1]
    assert 0 <= data["probability"] <= 1
    assert "request_id" in data
    assert "timestamp" in data

def test_predict_invalid_age(client):
    """Test validación: edad negativa"""
    payload = {
        "age": -5,
        "income": 75000,
        "credit_score": 720,
        "education": "bachelor",
        "employment_type": "full_time"
    }
    response = client.post("/v1/predict", json=payload)
    assert response.status_code == 422

def test_predict_missing_fields(client):
    """Test validación: faltan campos"""
    payload = {"age": 35}
    response = client.post("/v1/predict", json=payload)
    assert response.status_code == 422

def test_predict_credit_out_of_range(client):
    """Test validación: credit_score fuera de rango"""
    payload = {
        "age": 35,
        "income": 75000,
        "credit_score": 1000,
        "education": "bachelor",
        "employment_type": "full_time"
    }
    response = client.post("/v1/predict", json=payload)
    assert response.status_code == 422

def test_predict_invalid_type(client):
    """Test validación: tipo de dato incorrecto"""
    payload = {
        "age": "treinta y cinco",
        "income": 75000,
        "credit_score": 720,
        "education": "bachelor",
        "employment_type": "full_time"
    }
    response = client.post("/v1/predict", json=payload)
    assert response.status_code == 422