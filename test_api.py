"""Automated integration tests for AgroGenius AI (AFR01) FastAPI backend & ML engine."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ["ALLOW_LOCAL_FILE_DB_FALLBACK"] = "true"
os.environ["MONGODB_URI"] = "mongodb://localhost:27999"  # Force fast local fallback for unit tests

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_ml_metrics(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["project_id"] == "AFR01"
    assert data["ml_model"]["loaded"] is True
    assert data["ml_model"]["num_crops"] >= 22
    assert 0.5 < data["ml_model"]["test_accuracy"] <= 1.0


def test_auth_farm_and_history_flow(client: TestClient):
    email = "farmer.test@agrogenius.in"
    reg = client.post(
        "/api/auth/register",
        json={
            "full_name": "Ramesh Gowda",
            "email": email,
            "password": "StrongPassword123",
            "location": "Mandya, Karnataka",
            "preferred_language": "kn",
        },
    )
    if reg.status_code == 409:
        login = client.post(
            "/api/auth/login",
            json={"email": email, "password": "StrongPassword123"},
        )
        assert login.status_code == 200
        token = login.json()["access_token"]
    else:
        assert reg.status_code == 201
        token = reg.json()["access_token"]

    headers = {"Authorization": f"Bearer {token}"}

    # Create farm
    farm_res = client.post(
        "/api/farms",
        headers=headers,
        json={
            "farm_name": "Kaveri Green Acres",
            "location": "Mandya, Karnataka",
            "total_area_acres": 4.5,
            "primary_crop": "Rice",
            "soil_type": "alluvial",
            "nitrogen": 85,
            "phosphorus": 45,
            "potassium": 42,
            "ph": 6.4,
            "growth_stage": "development",
        },
    )
    assert farm_res.status_code == 201
    farm_id = farm_res.json()["id"]

    # Dashboard overview
    dash = client.get("/api/farms/dashboard/overview", headers=headers)
    assert dash.status_code == 200
    assert dash.json()["summary"]["total_farms"] >= 1

    # Crop recommendation saved to history
    crop_res = client.post(
        "/api/crops/recommend",
        headers=headers,
        json={
            "N": 82,
            "P": 48,
            "K": 40,
            "ph": 6.3,
            "temperature": 25,
            "humidity": 82,
            "rainfall": 220,
            "soil_type": "alluvial",
            "location": "Mandya, Karnataka",
            "season": "kharif",
            "farm_id": farm_id,
        },
    )
    assert crop_res.status_code == 200
    body = crop_res.json()
    assert body["best_crop"]["crop"] == "Rice"
    assert len(body["alternatives"]) == 3
    assert body["saved_to_history"] is True


def test_irrigation_sensor_honesty_and_advisory(client: TestClient):
    res = client.post(
        "/api/irrigation/advise",
        json={
            "crop_name": "Maize",
            "growth_stage": "mid_season",
            "soil_moisture_pct": 14.0,
            "soil_moisture_source": "manual_input",
            "soil_type": "loamy",
            "temperature_c": 31.0,
            "humidity_pct": 52.0,
            "expected_rainfall_mm": 0.0,
            "farm_area_acres": 3.0,
            "irrigation_method": "drip",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["sensor_status"]["is_live_hardware_connected"] is False
    assert "Manual Farmer Entry" in data["sensor_status"]["label"]
    assert data["decision"]["irrigate_today"] is True
    assert len(data["seven_day_schedule"]) == 7


def test_agroai_multilingual_separation(client: TestClient):
    for lang, msg in [
        ("en", "What should I do during heavy rainfall?"),
        ("hi", "भारी बारिश में मुझे क्या करना चाहिए?"),
        ("kn", "ಭಾರೀ ಮಳೆ ಬಂದಾಗ ನಾನು ಏನು ಮಾಡಬೇಕು?"),
    ]:
        res = client.post(
            "/api/assistant/chat",
            json={"message": msg, "language": lang},
        )
        assert res.status_code == 200
        d = res.json()
        assert d["language"] == lang
        assert "verified_agronomic_guidance" in d
        assert "general_ai_advice" in d
        assert len(d["verified_agronomic_guidance"]["points"]) >= 1


def test_analytics_and_qr_generation(client: TestClient):
    ana = client.get("/api/analytics/overview")
    assert ana.status_code == 200
    assert ana.json()["soil_health"]["overall_index"] > 0

    csv_res = client.get("/api/analytics/report/csv")
    assert csv_res.status_code == 200
    assert "AgroGenius AI" in csv_res.text

    qr_res = client.get("/api/qr/info", params={"url": "https://agrogenius-ai.vercel.app"})
    assert qr_res.status_code == 200
    assert qr_res.json()["is_local_url"] is False
    assert qr_res.json()["qr_data_url"].startswith("data:image/png;base64,")
