"""Unit tests for core ML, 300+ Rule Intelligence, Leaf Doctor CV, Irrigation, AgroAI, Soil-to-Harvest, and QR."""

from __future__ import annotations

import asyncio
import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import qrcode

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.agri_intelligence_kb import agri_intelligence_engine  # noqa: E402
from app.services.agroai_service import agroai_service  # noqa: E402
from app.services.irrigation_service import irrigation_service  # noqa: E402
from app.services.leaf_doctor_service import leaf_doctor_service  # noqa: E402
from app.services.ml_service import ml_service  # noqa: E402
from app.services.soil_to_harvest_service import soil_to_harvest_service  # noqa: E402
from app.services.weather_service import HTTPException, WeatherService  # noqa: E402


class TestCoreServices(unittest.TestCase):
    def test_300_plus_agronomic_rules(self):
        cat = agri_intelligence_engine.catalog(limit=10)
        self.assertGreaterEqual(cat["total_rules_in_engine"], 300)
        self.assertEqual(len(cat["rules"]), 10)

        hits = agri_intelligence_engine.evaluate_farm_context(
            {
                "crop": "Rice",
                "N": 30,
                "P": 20,
                "K": 20,
                "ph": 4.8,
                "organic_carbon_pct": 0.35,
                "soil_type": "alluvial",
                "wind_speed_kmh": 25,
            }
        )
        self.assertGreaterEqual(len(hits), 3)

    def test_leaf_doctor_cv_segmentation(self):
        # Create a healthy green leaf PNG in memory
        healthy_arr = np.zeros((120, 120, 3), dtype=np.uint8)
        healthy_arr[:, :] = (40, 165, 55)  # RGB rich chlorophyll green
        buf1 = io.BytesIO()
        Image.fromarray(healthy_arr).save(buf1, format="PNG")
        res_healthy = asyncio.run(
            leaf_doctor_service.diagnose_leaf(buf1.getvalue(), "healthy.png", "Rice", 26.0, 65.0)
        )
        self.assertGreater(res_healthy["measured_leaf_metrics"]["healthy_green_pct"], 80.0)
        self.assertEqual(res_healthy["primary_diagnosis"], "Healthy Foliage Profile")

        # Create a blighted leaf PNG with heavy brown necrotic spots
        blight_arr = np.zeros((120, 120, 3), dtype=np.uint8)
        blight_arr[:, :] = (45, 150, 55)
        blight_arr[15:85, 15:85] = (120, 55, 25)  # Brown necrotic lesion patch
        buf2 = io.BytesIO()
        Image.fromarray(blight_arr).save(buf2, format="PNG")
        res_blight = asyncio.run(
            leaf_doctor_service.diagnose_leaf(buf2.getvalue(), "blight.png", "Rice", 27.0, 86.0)
        )
        self.assertGreater(res_blight["measured_leaf_metrics"]["necrotic_brown_spot_pct"], 20.0)
        self.assertIn("Blight", res_blight["primary_diagnosis"])

    def test_ml_crop_recommendation(self):
        ml_service.load()
        metrics = ml_service.get_metrics()
        self.assertEqual(metrics["num_crops"], 26)
        self.assertGreater(metrics["test_accuracy"], 0.90)

        res = ml_service.recommend(
            {
                "N": 85,
                "P": 48,
                "K": 40,
                "ph": 6.4,
                "temperature": 25.0,
                "humidity": 82.0,
                "rainfall": 225.0,
                "soil_type": "alluvial",
                "location": "Mandya, Karnataka",
                "season": "kharif",
            },
            top_k=4,
        )
        self.assertEqual(res["best_crop"]["crop"], "Rice")
        self.assertEqual(len(res["alternatives"]), 3)

    def test_irrigation_advisory_and_sensor_honesty(self):
        adv = irrigation_service.compute_advisory(
            {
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
            }
        )
        self.assertFalse(adv["sensor_status"]["is_live_hardware_connected"])
        self.assertTrue(adv["decision"]["irrigate_today"])
        self.assertEqual(len(adv["seven_day_schedule"]), 7)

    def test_agroai_contextual_multilingual(self):
        for lang, msg in [
            ("en", "What should I do during heavy rainfall?"),
            ("hi", "भारी बारिश में मुझे क्या करना चाहिए?"),
            ("kn", "ಭಾರೀ ಮಳೆ ಬಂದಾಗ ನಾನು ಏನು ಮಾಡಬೇಕು?"),
        ]:
            reply = asyncio.run(
                agroai_service.ask(
                    msg,
                    language=lang,
                    farm_context={"farm_name": "Kaveri Plot", "primary_crop": "Rice", "soil_type": "alluvial", "nitrogen": 35, "ph": 6.2},
                    conversation_history=[{"role": "user", "content": "My rice is in vegetative stage"}],
                )
            )
            self.assertEqual(reply["language"], lang)
            self.assertTrue(reply["context_used"])
            self.assertIn("verified_agronomic_guidance", reply)
            self.assertIn("general_ai_advice", reply)

    def test_soil_to_harvest_with_organic_carbon(self):
        plan = asyncio.run(
            soil_to_harvest_service.generate_plan(
                {
                    "N": 78,
                    "P": 46,
                    "K": 42,
                    "ph": 6.4,
                    "organic_carbon_pct": 0.42,
                    "soil_moisture_pct": 23.0,
                    "soil_type": "loamy",
                    "location": "Mandya, Karnataka",
                    "farm_area_acres": 3.5,
                    "season": "kharif",
                    "water_source": "drip",
                    "budget_tier": "medium",
                    "temperature": 26.0,
                    "humidity": 78.0,
                    "rainfall": 195.0,
                }
            )
        )
        self.assertEqual(len(plan["roadmap"]), 6)
        self.assertEqual(plan["soil_health"]["organic_carbon_pct"]["value"], 0.42)
        self.assertIn("harvest_prediction", plan)
        self.assertIn("triggered_intelligence_rules", plan)

    def test_qr_generation(self):
        img = qrcode.make("https://agrogenius-ai.vercel.app")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        self.assertGreater(len(buf.getvalue()), 200)

    def test_live_weather_service_parsing_alerts_and_errors(self):
        svc = WeatherService()

        async def fake_http(url: str, params: dict, timeout: float = 10.0):
            if "geocoding-api" in url:
                if params["name"] == "Bengaluru, India":
                    return {"results": []}
                if params["name"] == "Bengaluru":
                    return {
                        "results": [
                            {
                                "name": "Bengaluru",
                                "admin1": "Karnataka",
                                "country": "India",
                                "latitude": 12.9719,
                                "longitude": 77.5937,
                                "timezone": "Asia/Kolkata",
                            }
                        ]
                    }
                return {"results": []}

            return {
                "timezone": "Asia/Kolkata",
                "current": {
                    "temperature_2m": 36.2,
                    "apparent_temperature": 38.0,
                    "relative_humidity_2m": 58,
                    "precipitation": 0.0,
                    "rain": 0.0,
                    "weather_code": 2,
                    "wind_speed_10m": 26.5,
                    "is_day": 1,
                },
                "hourly": {
                    "time": [f"2026-12-09T{h:02d}:00" for h in range(24)],
                    "temperature_2m": [25.0 + (h % 8) for h in range(24)],
                    "precipitation_probability": [20] * 24,
                    "precipitation": [0.0] * 24,
                },
                "daily": {
                    "time": [f"2026-12-0{9 + i}" for i in range(7)],
                    "weather_code": [2, 65, 61, 1, 0, 2, 3],
                    "temperature_2m_max": [36.5, 31.0, 29.0, 30.0, 31.0, 32.0, 30.5],
                    "temperature_2m_min": [21.0] * 7,
                    "precipitation_sum": [0.0, 42.5, 12.0, 0.0, 0.0, 2.0, 1.0],
                    "precipitation_probability_max": [20, 90, 60, 10, 10, 25, 20],
                    "wind_speed_10m_max": [28.0, 22.0, 14.0, 12.0, 10.0, 12.0, 11.0],
                    "et0_fao_evapotranspiration": [5.8, 3.2, 3.8, 4.5, 4.9, 4.7, 4.4],
                },
            }

        svc._http_get_json = fake_http  # type: ignore[method-assign]
        res = asyncio.run(svc.get_weather(location="Bengaluru, India"))
        self.assertEqual(res["location"], "Bengaluru, Karnataka, India")
        self.assertEqual(res["current"]["temperature_c"], 36.2)
        self.assertEqual(res["current"]["feels_like_c"], 38.0)
        self.assertEqual(res["current"]["wind_speed_kmh"], 26.5)
        self.assertEqual(len(res["weekly_forecast"]), 7)
        self.assertEqual(len(res["hourly_24h"]), 24)
        categories = {a["category"] for a in res["alerts"]}
        self.assertIn("heavy_rainfall", categories)
        self.assertIn("high_temperature", categories)
        self.assertIn("strong_winds", categories)
        self.assertGreaterEqual(len(res["farming_recommendations"]), 3)

        # Unknown city raises clean 404 HTTPException
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(svc.get_weather(location="NoSuchCityXYZ"))
        self.assertEqual(ctx.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
