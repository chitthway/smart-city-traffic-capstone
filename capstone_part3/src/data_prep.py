import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

SEVERE_WEATHER = {"Thunderstorm", "Snow", "Squall", "Heavy Snow"}
LOW_VISIBILITY_PATTERN = r"fog|mist|haze|heavy snow"
NUMERIC_WEATHER_COLS = ["temp", "rain_1h", "snow_1h", "clouds_all"]


def find_traffic_csv() -> Path:
    desktop_dir = Path.home() / "Desktop"
    exact_path = desktop_dir / "Metro_Interstate_Traffic_Volume.csv"
    if exact_path.exists():
        return exact_path

    matches = sorted(desktop_dir.glob("*etro*nterstate*.csv")) + sorted(
        desktop_dir.glob("metro_Interstate*.csv")
    )
    if matches:
        logger.warning(
            f"Exact filename not matched; using detected Desktop CSV: {matches[0]}"
        )
        return matches[0]

    raise FileNotFoundError(
        f"Could not find Metro Interstate traffic CSV on Desktop ({desktop_dir})."
    )


def bucket_congestion(volume: float, q1: float, q2: float, q3: float) -> str:
    if volume <= q1:
        return "Low"
    if volume <= q2:
        return "Medium"
    if volume <= q3:
        return "High"
    return "Severe"


def time_of_day_bucket(hour: int) -> str:
    if 6 <= hour < 12:
        return "Morning"
    if 12 <= hour < 17:
        return "Afternoon"
    if 17 <= hour < 21:
        return "Evening"
    return "Night"


def prepare_traffic_data(input_path: Path, output_dir: Path) -> pd.DataFrame:
    logger.info(f"Loading raw traffic dataset from: {input_path}")
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} rows and {df.shape[1]} columns.")

    # Parse timestamp and engineer time-based features
    df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce")
    invalid_dt = int(df["date_time"].isna().sum())
    if invalid_dt > 0:
        logger.warning(f"Dropping {invalid_dt} rows with invalid or missing date_time.")
        df = df.dropna(subset=["date_time"])

    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek
    df["month"] = df["date_time"].dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["is_rush_hour"] = df["hour"].isin([7, 8, 9, 16, 17, 18]).astype(int)
    df["time_of_day"] = df["hour"].apply(time_of_day_bucket)

    # Holiday flag
    if "holiday" in df.columns:
        df["is_holiday"] = (
            df["holiday"].fillna("None").astype(str).str.strip().ne("None").astype(int)
        )
    else:
        logger.warning("'holiday' column not found; defaulting is_holiday to 0.")
        df["is_holiday"] = 0

    # Cyclical encodings for hour and day of week
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)

    # Weather encodings and risk indicators
    df["weather_main"] = df["weather_main"].fillna("Unknown").astype(str)
    df["weather_description"] = df["weather_description"].fillna("").astype(str)
    df["is_severe_weather"] = df["weather_main"].isin(SEVERE_WEATHER).astype(int)
    df["is_low_visibility"] = (
        df["weather_description"]
        .str.contains(LOW_VISIBILITY_PATTERN, case=False, na=False)
        .astype(int)
    )
    df["is_risky_weather"] = (
        (df["is_severe_weather"] == 1) | (df["is_low_visibility"] == 1)
    ).astype(int)
    df["weather_main_code"] = df["weather_main"].astype("category").cat.codes

    # Clean numeric weather columns so downstream models do not fail on NaNs
    for col in NUMERIC_WEATHER_COLS:
        if col in df.columns:
            missing_cnt = int(df[col].isna().sum())
            if missing_cnt > 0:
                fill_val = float(df[col].median()) if col == "temp" else 0.0
                logger.warning(
                    f"Filling {missing_cnt} missing values in '{col}' with {fill_val}."
                )
                df[col] = df[col].fillna(fill_val)

    # One-hot encode weather_main for linear/logistic models
    weather_dummies = pd.get_dummies(
        df["weather_main"], prefix="weather", dtype=int
    )
    df = pd.concat([df, weather_dummies], axis=1)

    # Drop rows with missing target traffic_volume
    before_count = len(df)
    df = df.dropna(subset=["traffic_volume"])
    dropped_target = before_count - len(df)
    if dropped_target > 0:
        logger.warning(f"Dropped {dropped_target} rows missing 'traffic_volume'.")

    # Sort chronologically
    df = df.sort_values("date_time").reset_index(drop=True)

    # Congestion category from quartiles of traffic_volume
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).values
    df["congestion_category"] = df["traffic_volume"].apply(
        lambda v: bucket_congestion(v, q1, q2, q3)
    )

    # Proxy accident-risk label: High/Severe congestion + severe/low-visibility weather
    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    df["high_risk"] = (high_congestion & (df["is_risky_weather"] == 1)).astype(int)

    # Save immediately to disk
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_out = output_dir / "prepared_traffic_data.csv"
    df.to_csv(csv_out, index=False)
    logger.info(f"Saved prepared dataset immediately to: {csv_out}")

    parquet_out = output_dir / "prepared_traffic_data.parquet"
    try:
        df.to_parquet(parquet_out, index=False)
        logger.info(f"Saved prepared dataset immediately to: {parquet_out}")
    except Exception as exc:
        logger.warning(f"Parquet save skipped ({exc}); CSV saved successfully.")

    logger.info(
        f"Data preparation complete. Shape: {df.shape} | "
        f"Proxy high_risk count: {int(df['high_risk'].sum())}"
    )
    return df


if __name__ == "__main__":
    raw_csv = find_traffic_csv()
    prepare_traffic_data(
        raw_csv, Path(__file__).resolve().parent.parent / "data" / "processed"
    )
