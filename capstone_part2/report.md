# Traffic Analytics Pipeline Report — Methodology & Key Findings

## 1. Data Pipeline & Cleaning Methodology (`pipeline.py`)
The workflow ingests the raw **Metro Interstate Traffic Volume** dataset (`48,204` rows and `9` columns) using explicit `try/except` error handling (`FileNotFoundError`, `PermissionError`, `EmptyDataError`, `ParserError`, and `OSError`) without bare `except:` blocks.

Before any cleaning begins, schema validation verifies that all nine expected columns (`holiday`, `temp`, `rain_1h`, `snow_1h`, `clouds_all`, `weather_main`, `weather_description`, `date_time`, and `traffic_volume`) are present, logging an `ERROR` and exiting gracefully if validation fails.

Cleaning proceeds in auditable stages, each logged separately:
- **Date/Time Validation:** Parses `date_time` into timestamps and drops invalid entries with a `WARNING` log indicating affected rows and reason.
- **Categorical Standardisation:** Trims extra whitespace, normalises spacing, and applies consistent title casing across `holiday`, `weather_main`, and `weather_description`, logging modified cell counts at `WARNING`.
- **Duplicate Removal:** Removes exact duplicate rows (`17` duplicate records removed) with a `WARNING` log.
- **Impossible Value Detection & Monthly Median Imputation:** Flags physically implausible readings—such as temperatures `<= 0 K` (`10` rows) and rainfall values `< 0 mm` or `> 9,000 mm` (`1` row)—then uses explicit loops and conditional checks to impute missing/flagged entries using each calendar month's median rather than a single global mean. After cleaning, `48,187` rows remain.

All internal progress is recorded through `logging.getLogger(__name__)` using `Timestamp | Level | Module | Message` formatting configured once in `logging_config.py` (`StreamHandler` + `FileHandler`), avoiding `print()` for pipeline status.

---

## 2. Feature Engineering (`feature_engineering.py`)
From the `48,187 x 9` cleaned dataset, feature engineering expands the table to `48,187 x 20` columns (logging `INFO` shapes before and after transformation):
- **Temporal & Cyclical Features:** Extracts `hour`, `day_of_week`, and binary `is_weekend` (`1` for Saturday/Sunday, `0` otherwise), plus cyclical encodings `hour_sin` and `hour_cos` so midnight (`23:00` to `00:00`) remains continuous for downstream models.
- **Weather Features:** Converts Kelvin temperature to Celsius (`temp_celsius = temp - 273.15`), adds a rainfall indicator (`is_raining` where `rain_1h > 0`), and encodes `weather_main` as category codes (`weather_main_code`).
- **Scaled Numerical Features:** Computes Z-score standardisation for `temp_celsius` (`temp_celsius_zscore`) and Min-Max scaling for `traffic_volume` (`traffic_volume_minmax`).
- **Congestion Target (`congestion_level`):** Uses empirical quartiles (`Q25`, `Q50`, `Q75` of `traffic_volume`, logged at `DEBUG` level only) to classify traffic into `Low` (`<= Q25`), `Moderate` (`Q25` to `Q50`), `High` (`Q50` to `Q75`), and `Severe` (`> Q75`).

---

## 3. Visualisation Findings & Interpretations (`visualizations.py`)
1. **Hourly Traffic Demand (`figures/hourly_traffic_demand.png`):** Average traffic volume rises sharply during morning commute hours (around `07:00–08:00`) and reaches its highest sustained peak in the late afternoon/early evening (`15:00–17:00`), before dropping to its lowest levels overnight.
2. **Weekday vs. Weekend Traffic (`figures/weekday_vs_weekend_traffic.png`):** Weekdays have a higher overall average traffic volume (`3,533.3` vs. `2,570.7` on weekends) with pronounced morning and evening commuter peaks, whereas weekends follow a smoother midday curve without sharp rush-hour spikes.
3. **Temperature vs. Traffic (`figures/weather_vs_traffic.png`):** Traffic volume spans a wide range across temperatures (`temp_celsius`) rather than following a strict straight line, with higher traffic volumes clustering more frequently in moderate-to-warm conditions than during severe cold.

---

## 4. Command-Line Analytics App & Operational Notes (`cli_app/cli.py`)
The CLI application provides three query commands—`by-datetime`, `peak-hours`, and `compare-daytype`—logging every command invocation and its arguments at `INFO` level. Malformed dates or out-of-range parameters raise `ValueError`, log a clean `ERROR` message without a raw Python traceback, and display a clear message to the user.
