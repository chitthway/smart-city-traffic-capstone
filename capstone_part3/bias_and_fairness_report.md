# Bias and Fairness Report — Capstone Part 3 (Smart City Traffic Forecasting & Advisory)

## 1. Executive Summary
This report evaluates potential bias, coverage gaps, proxy-label risks, and uneven error behavior across our traffic forecasting (`v2_lstm_mlflow_7f8da93b`, LSTM run `7f8da93b3d8b4b70b17659edf29cfa78`, reference `test_r2 ~ 0.9169`, `test_rmse ~ 567.23`, `test_mae ~ 363.80`), recommendation (`recommendation_system/recommender.py`), deployment (`deployment/app.py`), and monitoring/alerting (`monitoring/monitor.py`, `monitoring/alerting.py`) workflows. While baseline test metrics show strong overall predictive fit, operational simulation (`current_mae = 666.67` vs. reference `~363.80`, `30.46%` mean volume shift, and `0.35` rain share shift) highlights how shifts across time periods, weather regimes, and proxy assumptions can create uneven performance and fairness risks.

## 2. Sampling and Coverage Limitations
- **Spatial & Corridor Coverage:** Traffic telemetry and simulated corridor inputs may over-represent major monitored arterials or segments with reliable sensor/data capture while under-representing secondary streets, local neighborhood roads, or newly developed corridors.
- **Temporal & Day-Type Coverage:** Commuter patterns on weekdays differ substantially from weekends, holidays, and late-night/early-morning hours. If training or reference sequences under-sample off-peak or overnight windows, predictions during low-volume or irregular periods may be less calibrated.
- **Weather & Environmental Regime Coverage:** Clear or moderate conditions typically dominate historical baselines compared to heavier rain or abrupt weather transitions. When rain share rises (e.g., from `0.15` to `0.50` in our Task 6.4 monitoring simulation), out-of-distribution weather regimes can expose coverage blind spots.

## 3. Proxy Labels and Associated Risks
- **Traffic Volume & Weather Multipliers as Proxies for Congestion & Travel Risk:** Where direct incident/congestion ground truth or real-time road-level disruption labels are unavailable or simulated, hourly traffic volume (`predicted_vehicles_per_hr`), sequence context, and weather multipliers act as proxies for congestion severity and travel friction.
- **Travel-Window & Recommendation Proxies:** Suggested low-traffic windows (such as `"6:00 AM and 7:00 AM"` in the deployment mock-up) rely on historical/baseline hourly profiles rather than personalized trip constraints, multimodal options, or live road closures.
- **Key Risks:**
  - *Misaligned Guidance:* A low predicted volume at a broad aggregate level may still mask localized bottlenecks, work zones, or road hazards, leading travelers or dispatchers to misjudge travel reliability.
  - *Amplification of Historical Patterns:* Relying on historical baselines as proxies can reinforce routine commuter assumptions while missing sudden anomalies or non-recurring events.

## 4. Uneven Error Distribution Across Conditions and Time Periods
- **Peak vs. Off-Peak & Overnight Hours:** High-volume morning/evening peak hours exhibit larger absolute traffic swings and higher variance than quiet overnight periods, which can elevate absolute errors (`MAE` / `RMSE`) even when relative error is moderate.
- **Adverse Weather & Distribution Shifts:** In our Task 6.4 monitoring run, higher traffic volumes (`30.46%` mean shift, from `2900.0` to `3783.3`) and increased rain share (`0.15` to `0.50`) coincided with elevated error (`current_mae = 666.67`, `ratio = 1.8325`; `current_rmse = 668.95`, `ratio = 1.1793`), triggering `ALERT / Requires investigation` in Task 6.5. Adverse weather and shifted distributions can therefore degrade accuracy disproportionately during challenging conditions.
- **Weekday vs. Weekend Dynamics:** Different trip purposes (commuting vs. leisure/errands) create distinct hourly curves; applying weekday-heavy patterns to weekends—or vice versa—can cause systematic over- or under-prediction.

## 5. Mitigation and Responsible AI Recommendations
- **Continuous Drift & Alert Monitoring:** Keep automated checks on prediction error ratios and feature/weather shifts (`monitoring/monitor.py` and `monitoring/alerting.py`) active so `ALERT / Requires investigation` states prompt timely review.
- **Stratified Evaluation & Slice Audits:** Track error metrics (`MAE`, `RMSE`, `R2`) across slices (peak vs. off-peak, weekday vs. weekend, weather conditions, and corridors) rather than relying solely on aggregate test scores.
- **Transparent Uncertainty & Human Oversight:** Surface caveats when proxy inputs or drift alerts occur, and treat automated timing/routing recommendations as decision support rather than sole authority during severe weather or anomalies.
