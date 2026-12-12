import logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = [
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume",
]


def load_raw_data(csv_path: str) -> pd.DataFrame | None:
    """Load raw CSV safely with specific exception handling and log shape."""
    path = Path(csv_path)
    try:
        df = pd.read_csv(path)
        logger.info(
            "Loaded raw dataset from '%s' with %d rows and %d columns.",
            path,
            df.shape[0],
            df.shape[1],
        )
        return df
    except (FileNotFoundError, PermissionError, pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        logger.error("Failed to load raw CSV file from '%s'.", path, exc_info=True)
        return None


def validate_schema(df: pd.DataFrame, expected_columns: list[str] = EXPECTED_COLUMNS) -> bool:
    """Validate that all expected columns exist before any cleaning runs."""
    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        logger.error(
            "Schema validation failed. Missing expected columns: %s",
            missing_cols,
            exc_info=True,
        )
        return False
    logger.info("Schema validation passed. All %d expected columns are present.", len(expected_columns))
    return True


def clean_traffic_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean dataset step by step with separate logs and explicit loops/conditionals."""
    cleaned_df = df.copy()

    # Step 1: Parse and validate date/time fields
    parsed_dt = pd.to_datetime(cleaned_df["date_time"], errors="coerce")
    invalid_dt_count = int(parsed_dt.isna().sum())
    if invalid_dt_count > 0:
        cleaned_df = cleaned_df.loc[parsed_dt.notna()].copy()
        cleaned_df["date_time"] = parsed_dt.loc[parsed_dt.notna()]
        logger.warning(
            "Dropped %d row(s) due to invalid or unparseable 'date_time' values.",
            invalid_dt_count,
        )
    else:
        cleaned_df["date_time"] = parsed_dt
    logger.info("Completed step: date/time parsing and validation.")

    # Step 2: Standardise inconsistent categorical values
    cat_cols = ["holiday", "weather_main", "weather_description"]
    cat_modified_rows = 0
    for col in cat_cols:
        before_series = cleaned_df[col].astype(str)
        standardized = (
            before_series.str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.title()
        )
        changed_mask = before_series != standardized
        changed_count = int(changed_mask.sum())
        if changed_count > 0:
            cat_modified_rows += changed_count
        cleaned_df[col] = standardized

    if cat_modified_rows > 0:
        logger.warning(
            "Standardised %d cell(s) across categorical columns (%s) due to whitespace/casing inconsistencies.",
            cat_modified_rows,
            ", ".join(cat_cols),
        )
    logger.info("Completed step: categorical value standardisation.")

    # Step 3: Remove exact duplicate rows
    before_dups = len(cleaned_df)
    cleaned_df = cleaned_df.drop_duplicates().copy()
    removed_dups = before_dups - len(cleaned_df)
    if removed_dups > 0:
        logger.warning(
            "Removed %d duplicate row(s) due to exact duplicate records.",
            removed_dups,
        )
    logger.info("Completed step: duplicate row check and removal.")

    # Step 4: Detect impossible values / outliers and impute by month using explicit loops/conditionals
    cleaned_df["_month"] = cleaned_df["date_time"].dt.month

    # Mark impossible temperature (<= 0 K) and impossible rainfall (> 9000 mm) as NaN first
    invalid_temp_mask = cleaned_df["temp"].isna() | (cleaned_df["temp"] <= 0)
    invalid_temp_count = int(invalid_temp_mask.sum())
    if invalid_temp_count > 0:
        cleaned_df.loc[invalid_temp_mask, "temp"] = float("nan")
        logger.warning(
            "Flagged %d row(s) in 'temp' as missing/impossible (<= 0 Kelvin or missing) for monthly median imputation.",
            invalid_temp_count,
        )

    invalid_rain_mask = cleaned_df["rain_1h"].isna() | (cleaned_df["rain_1h"] < 0) | (cleaned_df["rain_1h"] > 9000)
    invalid_rain_count = int(invalid_rain_mask.sum())
    if invalid_rain_count > 0:
        cleaned_df.loc[invalid_rain_mask, "rain_1h"] = float("nan")
        logger.warning(
            "Flagged %d row(s) in 'rain_1h' as missing/impossible (< 0 or > 9000 mm) for monthly median imputation.",
            invalid_rain_count,
        )

    # Explicit loop + conditional to impute monthly medians for 'temp' and 'rain_1h'
    for col in ["temp", "rain_1h"]:
        if cleaned_df[col].isna().any():
            imputed_this_col = 0
            for month_val in sorted(cleaned_df["_month"].dropna().unique()):
                month_mask = cleaned_df["_month"] == month_val
                missing_in_month = month_mask & cleaned_df[col].isna()
                count_in_month = int(missing_in_month.sum())
                if count_in_month > 0:
                    monthly_median = cleaned_df.loc[month_mask, col].median()
                    if pd.isna(monthly_median):
                        monthly_median = cleaned_df[col].median()
                    cleaned_df.loc[missing_in_month, col] = monthly_median
                    imputed_this_col += count_in_month
            if imputed_this_col > 0:
                logger.warning(
                    "Imputed %d row(s) in '%s' using month-specific median values.",
                    imputed_this_col,
                    col,
                )

    cleaned_df = cleaned_df.drop(columns=["_month"])
    logger.info("Completed step: impossible value detection and monthly median imputation.")

    return cleaned_df


def run_pipeline(csv_path: str = "data/Metro_Interstate_Traffic_Volume.csv") -> pd.DataFrame | None:
    """Run Task 1 data loading, schema validation, and cleaning."""
    logger.info("Starting Task 1 data pipeline.")
    df = load_raw_data(csv_path)
    if df is None:
        return None

    if not validate_schema(df):
        return None

    cleaned_df = clean_traffic_data(df)
    logger.info(
        "Task 1 pipeline completed successfully. Final cleaned shape: %d rows and %d columns.",
        cleaned_df.shape[0],
        cleaned_df.shape[1],
    )
    return cleaned_df


if __name__ == "__main__":
    from logging_config import setup_logging

    setup_logging(log_file="pipeline.log", debug=False)
    run_pipeline("data/Metro_Interstate_Traffic_Volume.csv")
