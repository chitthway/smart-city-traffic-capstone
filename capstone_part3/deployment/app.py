"""FastAPI mock-up deployment service for Capstone Part 3 (Task 6.3)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

WEATHER_MULTIPLIERS: dict[str, float] = {
    "clear": 1.00,
    "partly_cloudy": 1.03,
    "cloudy": 1.05,
    "rain": 1.15,
    "heavy_rain": 1.25,
}

WEEKDAY_HOURLY_BASE: dict[int, float] = {
    0: 950.0, 1: 720.0, 2: 650.0, 3: 780.0, 4: 1350.0, 5: 2250.0,
    6: 2700.0, 7: 3450.0, 8: 3900.0, 9: 3350.0, 10: 3100.0, 11: 3250.0,
    12: 3400.0, 13: 3300.0, 14: 3450.0, 15: 3750.0, 16: 4100.0, 17: 4450.0,
    18: 4200.0, 19: 3500.0, 20: 2850.0, 21: 2300.0, 22: 1750.0, 23: 1250.0,
}

WEEKEND_HOURLY_BASE: dict[int, float] = {
    0: 800.0, 1: 620.0, 2: 540.0, 3: 500.0, 4: 680.0, 5: 1120.0,
    6: 1430.0, 7: 1850.0, 8: 2350.0, 9: 2800.0, 10: 3150.0, 11: 3400.0,
    12: 3500.0, 13: 3450.0, 14: 3350.0, 15: 3200.0, 16: 3100.0, 17: 2950.0,
    18: 2750.0, 19: 2400.0, 20: 2050.0, 21: 1700.0, 22: 1300.0, 23: 980.0,
}


def configure_logging(level: int = logging.INFO) -> None:
    """Configure module logging with INFO and WARNING reporting."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )


def _load_model_metadata(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Load selected model metadata from model_registry.json and task4_mlflow_tracking.json."""
    registry_path = project_root / "deployment" / "model_registry.json"
    task4_path = project_root / "outputs" / "task4_mlflow_tracking.json"

    model_version = "v2_lstm_mlflow_7f8da93b"
    run_id = "7f8da93b3d8b4b70b17659edf29cfa78"
    model_type = "LSTM"

    if registry_path.exists():
        try:
            reg_data = json.loads(registry_path.read_text(encoding="utf-8"))
            if isinstance(reg_data, dict) and reg_data.get("selected_deployment_version"):
                model_version = str(reg_data["selected_deployment_version"])
            logger.info("Loaded model registry metadata from %s.", registry_path)
        except Exception as exc:
            logger.warning("Could not parse model_registry.json (%s); using defaults.", exc)
    else:
        logger.warning("model_registry.json not found at %s; using default model version.", registry_path)

    if task4_path.exists():
        try:
            t4_data = json.loads(task4_path.read_text(encoding="utf-8"))
            if isinstance(t4_data, dict):
                if t4_data.get("run_id"):
                    run_id = str(t4_data["run_id"])
                params = t4_data.get("params", {})
                if isinstance(params, dict) and params.get("model_type"):
                    model_type = str(params["model_type"])
            logger.info("Loaded Task 4 tracking metadata from %s.", task4_path)
        except Exception as exc:
            logger.warning("Could not parse task4_mlflow_tracking.json (%s); using defaults.", exc)
    else:
        logger.warning("task4_mlflow_tracking.json not found at %s; using default run_id.", task4_path)

    return {
        "model_version": model_version,
        "run_id": run_id,
        "model_type": model_type,
    }


def predict_traffic_volume(payload: dict[str, Any], project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Generate a simulated traffic volume prediction from input payload."""
    hour = int(payload.get("hour", 8))
    if hour < 0 or hour > 23:
        logger.warning("Received out-of-range hour=%d; clamping to [0, 23].", hour)
        hour = max(0, min(23, hour))

    day_type = str(payload.get("day_type", "weekday")).strip().lower()
    if day_type not in {"weekday", "weekend"}:
        logger.warning("Unrecognized day_type='%s'; defaulting to 'weekday'.", day_type)
        day_type = "weekday"

    weather_condition = str(payload.get("weather_condition", "clear")).strip().lower().replace(" ", "_")
    if weather_condition not in WEATHER_MULTIPLIERS:
        logger.warning(
            "Unrecognized weather_condition='%s'; defaulting multiplier to 1.00 ('clear').",
            weather_condition,
        )
        multiplier = 1.00
        weather_condition = "clear"
    else:
        multiplier = WEATHER_MULTIPLIERS[weather_condition]

    hourly_map = WEEKDAY_HOURLY_BASE if day_type == "weekday" else WEEKEND_HOURLY_BASE
    base_volume = hourly_map[hour]

    recent_history = payload.get("recent_volumes")
    history_adjustment = 0.0
    if isinstance(recent_history, list) and len(recent_history) > 0:
        try:
            numeric_vals = [float(x) for x in recent_history[-12:]]
            avg_recent = sum(numeric_vals) / len(numeric_vals)
            history_adjustment = 0.15 * (avg_recent - base_volume)
            logger.info("Applied recent_volumes sequence context (%d points).", len(numeric_vals))
        except Exception as exc:
            logger.warning("Invalid recent_volumes sequence (%s); ignoring sequence adjustment.", exc)

    predicted_volume = round(max(0.0, (base_volume + history_adjustment) * multiplier), 2)
    meta = _load_model_metadata(project_root)

    logger.info(
        "Served prediction: hour=%d, day_type=%s, weather=%s -> predicted_vehicles_per_hr=%.2f",
        hour,
        day_type,
        weather_condition,
        predicted_volume,
    )

    return {
        "status": "ok",
        "model_version": meta["model_version"],
        "run_id": meta["run_id"],
        "model_type": meta["model_type"],
        "inputs": {
            "hour": hour,
            "day_type": day_type,
            "weather_condition": weather_condition,
        },
        "predicted_vehicles_per_hr": predicted_volume,
        "recommended_low_traffic_window": "6:00 AM and 7:00 AM",
    }


def create_fastapi_app() -> Any:
    """Create FastAPI application instance if fastapi is installed."""
    from fastapi import Body, FastAPI

    app = FastAPI(
        title="Capstone Part 3 Traffic Prediction Mock API",
        version="1.0.0",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        logger.info("Health check endpoint invoked.")
        return {"status": "healthy", "service": "traffic-prediction-mockup"}

    @app.post("/predict")
    def predict(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        return predict_traffic_volume(payload)

    return app


def main() -> None:
    configure_logging()
    sample_payload = {
        "hour": 8,
        "day_type": "weekday",
        "weather_condition": "clear",
    }
    try:
        from fastapi.testclient import TestClient  # type: ignore

        app = create_fastapi_app()
        client = TestClient(app)
        health_resp = client.get("/health")
        pred_resp = client.post("/predict", json=sample_payload)
        result = {
            "mode": "fastapi_testclient",
            "health_status_code": health_resp.status_code,
            "predict_status_code": pred_resp.status_code,
            "prediction_response": pred_resp.json(),
        }
        logger.info("Verified FastAPI mock-up endpoints via TestClient.")
    except Exception as exc:
        logger.warning(
            "FastAPI/TestClient unavailable (%s); running direct service mock-up verification.",
            exc,
        )
        result = {
            "mode": "direct_service_mockup",
            "prediction_response": predict_traffic_volume(sample_payload),
        }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
