import argparse
import logging
from pathlib import Path
import sys
import pandas as pd

# Ensure project root is importable when running `python3 cli_app/cli.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from feature_engineering import engineer_features
from logging_config import setup_logging
from pipeline import run_pipeline

logger = logging.getLogger(__name__)


def load_processed_data(csv_path: str = "data/Metro_Interstate_Traffic_Volume.csv") -> pd.DataFrame | None:
    """Load, clean, and engineer features from the raw traffic dataset."""
    cleaned = run_pipeline(csv_path)
    if cleaned is None:
        return None
    return engineer_features(cleaned)


def query_by_datetime(df: pd.DataFrame, target_dt_str: str) -> str:
    """Query traffic volume, congestion level, and weather for a given date or date-time."""
    if not target_dt_str or not target_dt_str.strip():
        raise ValueError("Date/time value cannot be empty. Use YYYY-MM-DD or 'YYYY-MM-DD HH:MM'.")

    parsed_dt = pd.to_datetime(target_dt_str.strip(), errors="coerce")
    if pd.isna(parsed_dt):
        raise ValueError(
            f"Malformed date/time '{target_dt_str}'. Please use YYYY-MM-DD or 'YYYY-MM-DD HH:MM'."
        )

    has_time_component = (
        parsed_dt.hour != 0
        or parsed_dt.minute != 0
        or parsed_dt.second != 0
        or ":" in target_dt_str.strip()
    )

    if has_time_component:
        matches = df[df["date_time"] == parsed_dt]
        label = parsed_dt.strftime("%Y-%m-%d %H:%M:%S")
    else:
        matches = df[df["date_time"].dt.date == parsed_dt.date()]
        label = parsed_dt.strftime("%Y-%m-%d")

    if matches.empty:
        return f"No traffic or weather records found for '{label}'."

    avg_vol = matches["traffic_volume"].mean()
    avg_temp_c = matches["temp_celsius"].mean()
    avg_rain_mm = matches["rain_1h"].mean()
    top_weather = matches["weather_main"].mode().iloc[0] if not matches["weather_main"].mode().empty else "N/A"
    top_congestion = (
        matches["congestion_level"].mode().iloc[0]
        if "congestion_level" in matches.columns and not matches["congestion_level"].mode().empty
        else "N/A"
    )

    return (
        f"Traffic & Weather Summary for '{label}' ({len(matches)} record(s)):\n"
        f"  - Average Traffic Volume: {avg_vol:.1f} (Typical Congestion: {top_congestion})\n"
        f"  - Weather: {top_weather}, Avg Temp: {avg_temp_c:.1f} C, Avg Rain (1h): {avg_rain_mm:.2f} mm"
    )


def query_peak_hours(df: pd.DataFrame, top_n: int = 5) -> str:
    """Identify top high-traffic hours ranked by average traffic volume."""
    if top_n < 1 or top_n > 24:
        raise ValueError(f"Invalid '--top' value: {top_n}. Must be an integer between 1 and 24.")

    hourly = (
        df.groupby("hour", as_index=False)["traffic_volume"]
        .agg(avg_traffic="mean", records="count")
        .sort_values(by="avg_traffic", ascending=False)
        .head(top_n)
    )

    lines = [f"Top {top_n} High-Traffic Hours:"]
    for _, row in hourly.iterrows():
        hr = int(row["hour"])
        lines.append(
            f"  - Hour {hr:02d}:00 | Avg Traffic: {row['avg_traffic']:.1f} ({int(row['records'])} records)"
        )
    return "\n".join(lines)


def query_compare_daytype(df: pd.DataFrame) -> str:
    """Compare average traffic volume between weekdays and weekends."""
    summary = (
        df.assign(day_type=df["is_weekend"].map({0: "Weekday", 1: "Weekend"}))
        .groupby("day_type")["traffic_volume"]
        .agg(["mean", "median", "count"])
    )

    weekday_mean = summary.loc["Weekday", "mean"]
    weekend_mean = summary.loc["Weekend", "mean"]
    diff = weekday_mean - weekend_mean

    return (
        "Weekday vs. Weekend Traffic Comparison:\n"
        f"  - Weekday: Avg = {weekday_mean:.1f}, Median = {summary.loc['Weekday', 'median']:.1f}, "
        f"Count = {int(summary.loc['Weekday', 'count'])}\n"
        f"  - Weekend: Avg = {weekend_mean:.1f}, Median = {summary.loc['Weekend', 'median']:.1f}, "
        f"Count = {int(summary.loc['Weekend', 'count'])}\n"
        f"  - Difference (Weekday - Weekend Avg): {diff:+.1f}"
    )


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser supporting at least three traffic analytics commands."""
    parser = argparse.ArgumentParser(description="Mini Traffic Analytics CLI Application")
    parser.add_argument(
        "--csv",
        default="data/Metro_Interstate_Traffic_Volume.csv",
        help="Path to raw traffic CSV file (default: data/Metro_Interstate_Traffic_Volume.csv)",
    )
    parser.add_argument(
        "--log-file",
        default="pipeline.log",
        help="Path to log file (default: pipeline.log)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG logging level",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    dt_parser = subparsers.add_parser("by-datetime", help="Query traffic and weather for a specific date or date-time")
    dt_parser.add_argument(
        "--datetime",
        required=True,
        help="Target date/time (e.g., 2016-05-01 or '2016-05-01 08:00')",
    )

    peak_parser = subparsers.add_parser("peak-hours", help="Identify highest-traffic hours")
    peak_parser.add_argument(
        "--top",
        type=int,
        default=5,
        help="Number of top hours to display (1-24, default: 5)",
    )

    subparsers.add_parser("compare-daytype", help="Compare weekday vs. weekend traffic")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the CLI application."""
    setup_logging(log_file="pipeline.log", debug="--debug" in (argv if argv is not None else sys.argv[1:]))
    parser = build_parser()

    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        if exc.code != 0:
            logger.error("Invalid CLI arguments supplied (exit code %s).", exc.code)
        return int(exc.code) if exc.code is not None else 1

    setup_logging(log_file=args.log_file, debug=args.debug)

    arg_summary = {k: v for k, v in vars(args).items() if k not in {"command", "log_file", "debug"}}
    logger.info("Invoked CLI command '%s' with arguments: %s", args.command, arg_summary)

    try:
        df = load_processed_data(args.csv)
        if df is None:
            logger.error("CLI aborted because data pipeline could not produce processed data.")
            print("Error: Could not load or process dataset. Check pipeline.log for details.")
            return 1

        if args.command == "by-datetime":
            result = query_by_datetime(df, args.datetime)
        elif args.command == "peak-hours":
            result = query_peak_hours(df, args.top)
        elif args.command == "compare-daytype":
            result = query_compare_daytype(df)
        else:
            logger.error("Unsupported CLI command: '%s'", args.command)
            print(f"Error: Unsupported command '{args.command}'.")
            return 1

        print(result)
        return 0

    except ValueError as exc:
        logger.error("Invalid user input for command '%s': %s", args.command, exc)
        print(f"Input Error: {exc}")
        return 1
    except Exception:
        logger.error("Unexpected error while executing CLI command '%s'.", args.command, exc_info=True)
        print("Error: An unexpected error occurred. Please check pipeline.log for details.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
