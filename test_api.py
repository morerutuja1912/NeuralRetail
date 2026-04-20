from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_demand_prediction():
    payload = {
        "sku": "SKU1",
        "values": [10]*28
    }
    headers = {"x-api-key": "secret123"}

    response = client.post("/predict/demand", json=payload, headers=headers)

    assert response.status_code == 200
    assert "forecast" in response.json()