import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create ML-ready time, weather, scaled numerical, and congestion target features."""
    logger.info(
        "Before feature engineering, dataset shape is %d rows and %d columns.",
        df.shape[0],
        df.shape[1],
    )

    feat_df = df.copy()

    # 1. Time features + cyclical encoding
    feat_df["hour"] = feat_df["date_time"].dt.hour
    feat_df["day_of_week"] = feat_df["date_time"].dt.dayofweek
    feat_df["is_weekend"] = np.where(feat_df["day_of_week"] >= 5, 1, 0)

    feat_df["hour_sin"] = np.sin(2 * np.pi * feat_df["hour"] / 24.0)
    feat_df["hour_cos"] = np.cos(2 * np.pi * feat_df["hour"] / 24.0)
    logger.info("Engineered time features and cyclical hour encoding.")

    # 2. Weather features
    feat_df["temp_celsius"] = feat_df["temp"] - 273.15
    feat_df["is_raining"] = np.where(feat_df["rain_1h"] > 0, 1, 0)
    feat_df["weather_main_code"] = feat_df["weather_main"].astype("category").cat.codes
    logger.info("Engineered weather features and encoded categorical weather indicator.")

    # 3. Normalised / scaled numerical features (2 continuous variables)
    temp_std = feat_df["temp_celsius"].std()
    if temp_std > 0:
        feat_df["temp_celsius_zscore"] = (feat_df["temp_celsius"] - feat_df["temp_celsius"].mean()) / temp_std
    else:
        feat_df["temp_celsius_zscore"] = 0.0

    vol_min = feat_df["traffic_volume"].min()
    vol_max = feat_df["traffic_volume"].max()
    if vol_max > vol_min:
        feat_df["traffic_volume_minmax"] = (feat_df["traffic_volume"] - vol_min) / (vol_max - vol_min)
    else:
        feat_df["traffic_volume_minmax"] = 0.0
    logger.info("Created scaled features for 'temp_celsius' and 'traffic_volume'.")

    # 4. Data-driven congestion target using quartiles (logged at DEBUG level only)
    q25, q50, q75 = np.percentile(feat_df["traffic_volume"], [25, 50, 75])
    logger.debug(
        "Traffic volume quartile thresholds -> Q25: %.2f, Q50 (median): %.2f, Q75: %.2f",
        q25,
        q50,
        q75,
    )

    conditions = [
        feat_df["traffic_volume"] <= q25,
        (feat_df["traffic_volume"] > q25) & (feat_df["traffic_volume"] <= q50),
        (feat_df["traffic_volume"] > q50) & (feat_df["traffic_volume"] <= q75),
        feat_df["traffic_volume"] > q75,
    ]
    choices = ["Low", "Moderate", "High", "Severe"]
    feat_df["congestion_level"] = np.select(conditions, choices, default="Moderate")
    logger.info("Created 'congestion_level' target using quartile thresholds.")

    logger.info(
        "After feature engineering, dataset shape is %d rows and %d columns.",
        feat_df.shape[0],
        feat_df.shape[1],
    )
    return feat_df


if __name__ == "__main__":
    from logging_config import setup_logging
    from pipeline import run_pipeline

    setup_logging(log_file="pipeline.log", debug=False)
    cleaned = run_pipeline("data/Metro_Interstate_Traffic_Volume.csv")
    if cleaned is not None:
        engineer_features(cleaned)
        
