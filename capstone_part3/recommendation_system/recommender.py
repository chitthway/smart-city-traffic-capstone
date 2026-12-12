"""Travel timing recommendation engine for Capstone Part 3."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logger for module-level INFO and WARNING reporting."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )


def _format_hour_range(start_hour: int, end_hour: int) -> str:
    """Format an integer hour range into a readable 12-hour clock window."""
    def fmt(h: int) -> str:
        h_mod = h % 24
        suffix = "AM" if h_mod < 12 else "PM"
        hour_12 = h_mod % 12
        if hour_12 == 0:
            hour_12 = 12
        return f"{hour_12}:00 {suffix}"

    return f"{fmt(start_hour)} and {fmt(end_hour)}"


def _build_fallback_hourly_profile() -> pd.DataFrame:
    """Build a fallback hourly profile when raw data cannot be loaded."""
    logger.warning(
        "Using fallback empirical traffic profile because raw dataset could not be loaded."
    )
    rows: list[dict[str, Any]] = []
    for is_weekend in (0, 1):
        for hour in range(24):
            if is_weekend == 0:
                if 7 <= hour <= 9 or 16 <= hour <= 18:
                    vol = 4800.0 + 400.0 * np.sin((hour - 6) * np.pi / 4)
                elif 10 <= hour <= 14:
                    vol = 3100.0 + 250.0 * np.cos((hour - 12) * np.pi / 4)
                elif hour < 6 or hour >= 22:
                    vol = 1200.0 + 300.0 * ((hour + 1) % 6) / 6.0
                else:
                    vol = 2700.0
            else:
                if 11 <= hour <= 16:
                    vol = 3600.0 + 200.0 * np.sin((hour - 11) * np.pi / 5)
                elif hour < 7 or hour >= 22:
                    vol = 1350.0 + 200.0 * ((hour + 1) % 5) / 5.0
                else:
                    vol = 2600.0
            rows.append(
                {
                    "is_weekend": is_weekend,
                    "hour": hour,
                    "avg_volume": float(round(vol, 2)),
                    "sample_count": 0,
                }
            )
    return pd.DataFrame(rows)


def load_traffic_profile(project_root: Path) -> tuple[pd.DataFrame, str]:
    """Load historical traffic data via src.data_prep if available, else fallback."""
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    try:
        import data_prep  # type: ignore

        logger.info("Attempting to load prepared traffic dataset via src.data_prep.")
        df: pd.DataFrame | None = None
        for attr in ("load_and_prepare_data", "prepare_data", "load_data", "get_data"):
            fn = getattr(data_prep, attr, None)
            if callable(fn):
                res = fn()
                if isinstance(res, pd.DataFrame):
                    df = res
                    break
                if isinstance(res, tuple) and len(res) > 0 and isinstance(res[0], pd.DataFrame):
                    df = res[0]
                    break

        if df is None or df.empty:
            logger.warning("src.data_prep did not return a non-empty DataFrame.")
            return _build_fallback_hourly_profile(), "fallback_empirical_profile"

        # Identify target and hour/weekend columns flexibly
        target_col = next(
            (c for c in ("traffic_volume", "volume", "target") if c in df.columns),
            None,
        )
        if target_col is None:
            logger.warning("No traffic volume target column found in prepared DataFrame.")
            return _build_fallback_hourly_profile(), "fallback_empirical_profile"

        work = df.copy()
        if "hour" not in work.columns:
            dt_col = next(
                (c for c in ("date_time", "timestamp", "datetime") if c in work.columns),
                None,
            )
            if dt_col is not None:
                parsed = pd.to_datetime(work[dt_col], errors="coerce")
                work["hour"] = parsed.dt.hour
                if "is_weekend" not in work.columns:
                    work["is_weekend"] = (parsed.dt.dayofweek >= 5).astype(int)
            elif {"hour_sin", "hour_cos"}.issubset(work.columns):
                angles = np.arctan2(work["hour_sin"], work["hour_cos"])
                work["hour"] = np.round((angles % (2 * np.pi)) * 24.0 / (2 * np.pi)).astype(int) % 24
            else:
                logger.warning("Unable to derive 'hour' column; falling back to empirical profile.")
                return _build_fallback_hourly_profile(), "fallback_empirical_profile"

        if "is_weekend" not in work.columns:
            logger.warning("'is_weekend' column missing; inferring from day_of_week or defaulting to 0.")
            if "day_of_week" in work.columns:
                work["is_weekend"] = (work["day_of_week"] >= 5).astype(int)
            else:
                work["is_weekend"] = 0

        work = work.dropna(subset=["hour", target_col]).copy()
        work["hour"] = work["hour"].astype(int) % 24
        work["is_weekend"] = work["is_weekend"].astype(int)

        grouped = (
            work.groupby(["is_weekend", "hour"], as_index=False)[target_col]
            .agg(avg_volume="mean", sample_count="count")
        )
        if len(grouped) < 24:
            logger.warning("Incomplete hourly coverage (%d rows); augmenting with fallback.", len(grouped))
            fb = _build_fallback_hourly_profile()
            grouped = (
                pd.concat([grouped, fb], ignore_index=True)
                .drop_duplicates(subset=["is_weekend", "hour"], keep="first")
                .sort_values(["is_weekend", "hour"])
                .reset_index(drop=True)
            )

        logger.info(
            "Loaded historical hourly traffic profile with %d (is_weekend, hour) cells.",
            len(grouped),
        )
        return grouped, "historical_dataset_via_src_data_prep"

    except Exception as exc:
        logger.warning("Could not load dataset from src.data_prep (%s); using fallback.", exc)
        return _build_fallback_hourly_profile(), "fallback_empirical_profile"


def recommend_travel_window(
    profile_df: pd.DataFrame,
    day_type: str = "weekday",
    weather_condition: str = "clear",
    window_hours: int = 1,
) -> dict[str, Any]:
    """Recommend lower-traffic travel windows for a given day_type and weather_condition."""
    day_norm = day_type.strip().lower()
    if day_norm not in {"weekday", "weekend"}:
        logger.warning("Unrecognized day_type '%s'; defaulting to 'weekday'.", day_type)
        day_norm = "weekday"

    weather_norm = weather_condition.strip().lower()
    weather_multipliers = {
        "clear": 1.00,
        "clouds": 1.02,
        "cloudy": 1.02,
        "rain": 1.15,
        "drizzle": 1.10,
        "storm": 1.25,
        "thunderstorm": 1.25,
        "fog": 1.12,
        "snow": 1.22,
    }
    if weather_norm not in weather_multipliers:
        logger.warning(
            "Unrecognized weather_condition '%s'; defaulting multiplier to 1.05.",
            weather_condition,
        )
    multiplier = weather_multipliers.get(weather_norm, 1.05)

    is_weekend_flag = 1 if day_norm == "weekend" else 0
    sub = profile_df[profile_df["is_weekend"] == is_weekend_flag].copy()
    if sub.empty:
        logger.warning("No rows for is_weekend=%d; using full profile average.", is_weekend_flag)
        sub = profile_df.groupby("hour", as_index=False)["avg_volume"].mean()

    sub = sub.sort_values("hour").reset_index(drop=True)
    sub["adjusted_volume"] = sub["avg_volume"] * multiplier

    # Evaluate candidate sliding windows (preferring non-overnight 05:00-22:00 when possible)
    candidates: list[dict[str, Any]] = []
    for start_h in range(24):
        end_h = (start_h + window_hours) % 24
        hours_in_win = [(start_h + k) % 24 for k in range(window_hours)]
        win_rows = sub[sub["hour"].isin(hours_in_win)]
        mean_adj_vol = float(win_rows["adjusted_volume"].mean())
        mean_raw_vol = float(win_rows["avg_volume"].mean())
        is_daytime = all(6 <= h <= 21 for h in hours_in_win)
        candidates.append(
            {
                "start_hour": start_h,
                "end_hour": end_h,
                "window_label": _format_hour_range(start_h, end_h),
                "mean_raw_volume": round(mean_raw_vol, 1),
                "mean_adjusted_volume": round(mean_adj_vol, 1),
                "is_daytime": is_daytime,
            }
        )

    daytime_cands = [c for c in candidates if c["is_daytime"]]
    pool = daytime_cands if daytime_cands else candidates
    best = min(pool, key=lambda x: x["mean_adjusted_volume"])

    weather_note = (
        f"under {weather_norm} weather conditions (expected traffic factor {multiplier:.2f}x)"
        if weather_norm != "clear"
        else "under clear weather conditions"
    )
    recommendation_text = (
        f"For a {day_norm} journey {weather_note}, consider travelling between "
        f"{best['window_label']}, when traffic volumes are typically lower "
        f"(estimated ~{best['mean_adjusted_volume']:,.0f} vehicles/hr along the corridor)."
    )

    logger.info(
        "Generated recommendation for day_type=%s, weather=%s -> window=%s (est_vol=%.1f).",
        day_norm,
        weather_norm,
        best["window_label"],
        best["mean_adjusted_volume"],
    )

    return {
        "day_type": day_norm,
        "weather_condition": weather_norm,
        "weather_multiplier": multiplier,
        "recommended_window": best["window_label"],
        "estimated_hourly_volume": best["mean_adjusted_volume"],
        "baseline_hourly_volume": best["mean_raw_volume"],
        "recommendation": recommendation_text,
    }


def run_recommendation_suite(project_root: Path, output_json: Path) -> dict[str, Any]:
    """Generate recommendations across standard scenarios and save JSON deliverable."""
    logger.info("Starting traffic recommendation suite for project: %s", project_root)
    profile_df, source_name = load_traffic_profile(project_root)

    scenarios = [
        ("weekday", "clear"),
        ("weekday", "rain"),
        ("weekend", "clear"),
        ("weekend", "rain"),
    ]
    results = [
        recommend_travel_window(profile_df, day_type=d, weather_condition=w)
        for d, w in scenarios
    ]

    payload: dict[str, Any] = {
        "task": "Task 5: Traffic Recommendation System",
        "focus": "Travel timing recommendation for single-corridor traffic",
        "profile_source": source_name,
        "recommendations": results,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved Task 5 recommendations to: %s", output_json)
    return payload


def main() -> None:
    configure_logging()
    default_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(
        description="Single-corridor travel timing recommendation engine."
    )
    parser.add_argument(
        "--day-type",
        type=str,
        default="weekday",
        help="Day type: weekday or weekend.",
    )
    parser.add_argument(
        "--weather",
        type=str,
        default="clear",
        help="Weather condition: clear, clouds, rain, drizzle, storm, fog.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=default_root / "outputs" / "task5_recommendations.json",
        help="Path to save recommendation JSON.",
    )
    args = parser.parse_args()

    payload = run_recommendation_suite(default_root, args.output_json)
    single_rec = recommend_travel_window(
        load_traffic_profile(default_root)[0],
        day_type=args.day_type,
        weather_condition=args.weather,
    )
    # Direct output intended for end user of CLI tool
    print(single_rec["recommendation"])
    print(f"Saved scenario summary to: {args.output_json}")


if __name__ == "__main__":
    main()
