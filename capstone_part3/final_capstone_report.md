# Final Capstone Report — Smart City Traffic Forecasting & Advisory (Capstone Part 3)

## 1. Executive Summary
This report presents the end-to-end methodology, model development, tracking, deployment simulation, monitoring, alerting, and responsible AI findings for **Capstone Part 3**. Across the pipeline, we established modular source code (`src/`), saved models (`models/`), evaluation and tracking artifacts (`outputs/`), MLflow experiment logs (`mlflow/`), a travel/low-traffic recommendation engine (`recommendation_system/`), a FastAPI deployment mock-up (`deployment/app.py`), drift monitoring and alerting modules (`monitoring/monitor.py`, `monitoring/alerting.py`), and a dedicated bias and fairness assessment (`bias_and_fairness_report.md`).

Our selected sequence model (`v2_lstm_mlflow_7f8da93b`, MLflow run `7f8da93b3d8b4b70b17659edf29cfa78`) achieved strong baseline benchmark performance (`test_r2 ~ 0.9169`, `test_rmse ~ 567.23`, `test_mae ~ 363.80`), served successfully via `TestClient` (`health_status_code: 200`, `predict_status_code: 200`), and demonstrated operational drift and alert detection in simulation (`current_mae = 666.67` vs. reference `~363.80`, `30.46%` mean volume shift, `0.35` rain share shift, triggering **`ALERT / Requires investigation`**).

---

## 2. Pipeline Architecture & Methodology Across Tasks

### Tasks 1–3: Data Preparation, Feature Engineering & Baseline/Sequence Modeling
- Prepared corridor traffic sequences and contextual features (such as hour of day, day type, weather conditions, and historical traffic volume windows) under `src/` with structured outputs saved under `outputs/` and models under `models/`.
- Evaluated baseline and sequence modeling approaches to capture temporal dependencies in hourly traffic demand while maintaining reproducible execution and structured logging (`logging.getLogger(__name__)` with `INFO` and `WARNING` levels).

### Task 4: Experiment Tracking & Model Selection (MLflow)
- Logged training runs, parameters, and evaluation metrics in MLflow (`mlflow/` and `outputs/task4_mlflow_tracking.json`), selecting the LSTM model (`run_id: "7f8da93b3d8b4b70b17659edf29cfa78"`, version identifier `v2_lstm_mlflow_7f8da93b`) with baseline reference metrics around `test_r2 ~ 0.9169`, `test_rmse ~ 567.23`, and `test_mae ~ 363.80`.

### Task 5: Recommendation System
- Built `recommendation_system/` (`recommendation_system/recommender.py`) to translate traffic forecasts and temporal/weather context into actionable travel guidance, such as identifying favorable low-traffic travel windows alongside volume forecasts.

### Tasks 6.1–6.3: Model Versioning, Registry & FastAPI Deployment Mock-Up
- **Model Versioning & Registry (Task 6.2):** Linked tracked model metadata and version identifiers (`v2_lstm_mlflow_7f8da93b`, run `7f8da93b3d8b4b70b17659edf29cfa78`) in `deployment/model_registry.json` alongside `outputs/task4_mlflow_tracking.json`.
- **FastAPI Deployment Mock-Up (Task 6.3):** Implemented `deployment/app.py` exposing `GET /health` and `POST /predict`. Verification via `TestClient` returned `Return code: 0`, `health_status_code: 200`, and `predict_status_code: 200`, returning `predicted_vehicles_per_hr: 3900.0` and `recommended_low_traffic_window: "6:00 AM and 7:00 AM"` for a sample weekday clear-weather input at `hour: 8`.

### Tasks 6.4–6.5: Monitoring & Alerting
- **Monitoring (Task 6.4):** Created `monitoring/monitor.py` to check both **prediction error drift** and **feature distribution drift**, exporting `monitoring/task6_4_monitoring_summary.json` (`Return code: 0`). In the simulated scenario, elevated errors (`current_mae = 666.67`, `ratio = 1.8325`; `current_rmse = 668.95`, `ratio = 1.1793`) and feature shifts (`30.46%` mean traffic volume shift from `2900.0` to `3783.3`; `0.35` rain share shift from `0.15` to `0.50`) triggered `WARNING` logs.
- **Alerting (Task 6.5):** Created `monitoring/alerting.py` to classify system health as **`PASS / Normal`** or **`ALERT / Requires investigation`**, exporting `monitoring/task6_5_alerting_summary.json` (`Return code: 0`). Because drift was detected in Task 6.4, the mechanism reported **`ALERT / Requires investigation`** with clear trigger reasons and investigation guidance.

### Tasks 7.1–7.2: Bias, Fairness, Governance & Sustainability
- **Bias and Fairness (Task 7.1):** Authored `bias_and_fairness_report.md` detailing sampling/coverage limitations (corridor, time-of-day/day-type, and weather regimes), proxy label risks (traffic volume, weather multipliers, and travel-window proxies), and uneven error distribution across peak/off-peak hours, weekdays/weekends, and adverse weather/drift periods.
- **Governance and Sustainability (Task 7.2):** Established pre-deployment oversight requirements (benchmark validation, MLflow/registry lineage, drift/alert gates, and human-in-the-loop review) and resource/energy trade-offs (balancing LSTM sequence compute and drift-triggered retraining against lighter baselines and selective inference).

---

## 3. Key Findings & Operational Takeaways
1. **Strong Baseline Fit vs. Drift Sensitivity:** While `v2_lstm_mlflow_7f8da93b` performs strongly under baseline conditions (`test_r2 ~ 0.9169`, `test_mae ~ 363.80`, `test_rmse ~ 567.23`), significant shifts in rain share (`+0.35`) and traffic volume (`+30.46%`) can substantially increase error (`current_mae = 666.67`), making drift detection essential.
2. **End-to-End Reproducibility & Observability:** Integrating MLflow tracking, a versioned registry, FastAPI `TestClient` checks, and automated `PASS / Normal` vs. `ALERT / Requires investigation` alerting provides transparent operational visibility.
3. **Responsible Deployment Guardrails:** Proxy indicators and aggregate recommendations should be paired with slice-level error evaluation, human review during weather/volume anomalies, and resource-aware retraining triggers.
