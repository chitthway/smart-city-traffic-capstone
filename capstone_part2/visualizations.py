import logging
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)

# Short interpretations for each figure (used in documentation and reports)
FIGURE_INTERPRETATIONS = {
    "hourly_traffic_demand": (
        "Traffic volume peaks during morning commute hours (around 7:00-8:00 AM) "
        "and afternoon/evening rush hours (around 4:00-5:00 PM), while dropping "
        "substantially during late night and early morning hours."
    ),
    "weekday_vs_weekend_traffic": (
        "Weekdays show sharper morning and evening commuter peaks, whereas weekends "
        "display a smoother midday build-up with lower peak rush-hour congestion."
    ),
    "weather_vs_traffic": (
        "Moderate-to-warm temperatures and clear/non-severe conditions generally "
        "coincide with higher traffic activity, while extreme cold or heavy weather "
        "events show noticeable shifts in volume and distribution."
    ),
}


def plot_hourly_traffic(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot average traffic volume by hour of day and save figure."""
    hourly_avg = df.groupby("hour", as_index=False)["traffic_volume"].mean()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hourly_avg["hour"], hourly_avg["traffic_volume"], marker="o", linewidth=2)
    ax.set_title("Average Traffic Volume by Hour of Day")
    ax.set_xlabel("Hour of Day (0-23)")
    ax.set_ylabel("Average Traffic Volume")
    ax.set_xticks(range(0, 24))
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()

    save_path = output_dir / "hourly_traffic_demand.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    logger.info("Saved figure to '%s'.", save_path)
    return save_path


def plot_weekday_vs_weekend(df: pd.DataFrame, output_dir: Path) -> Path:
    """Compare hourly traffic patterns between weekdays and weekends."""
    day_hourly = (
        df.assign(day_type=df["is_weekend"].map({0: "Weekday", 1: "Weekend"}))
        .groupby(["hour", "day_type"], as_index=False)["traffic_volume"]
        .mean()
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    for day_type, group in day_hourly.groupby("day_type"):
        ax.plot(group["hour"], group["traffic_volume"], marker="o", linewidth=2, label=day_type)

    ax.set_title("Weekday vs. Weekend Hourly Traffic Volume")
    ax.set_xlabel("Hour of Day (0-23)")
    ax.set_ylabel("Average Traffic Volume")
    ax.set_xticks(range(0, 24))
    ax.legend(title="Day Type")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()

    save_path = output_dir / "weekday_vs_weekend_traffic.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    logger.info("Saved figure to '%s'.", save_path)
    return save_path


def plot_temperature_vs_traffic(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot temperature (Celsius) against traffic volume and save figure."""
    sample_df = df.sample(n=min(5000, len(df)), random_state=42)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(
        sample_df["temp_celsius"],
        sample_df["traffic_volume"],
        alpha=0.25,
        s=12,
    )
    ax.set_title("Temperature (Celsius) vs. Traffic Volume")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Traffic Volume")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()

    save_path = output_dir / "weather_vs_traffic.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    logger.info("Saved figure to '%s'.", save_path)
    return save_path


def generate_visualizations(df: pd.DataFrame, output_dir: str = "figures") -> list[Path]:
    """Generate and save all required traffic visualisations."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    logger.info("Starting Task 3 traffic visualisations.")
    saved_paths = [
        plot_hourly_traffic(df, out_path),
        plot_weekday_vs_weekend(df, out_path),
        plot_temperature_vs_traffic(df, out_path),
    ]
    logger.info("Completed Task 3 visualisations. Total figures saved: %d.", len(saved_paths))
    return saved_paths


if __name__ == "__main__":
    from logging_config import setup_logging
    from pipeline import run_pipeline
    from feature_engineering import engineer_features

    setup_logging(log_file="pipeline.log", debug=False)
    cleaned = run_pipeline("data/Metro_Interstate_Traffic_Volume.csv")
    if cleaned is not None:
        featured = engineer_features(cleaned)
        generate_visualizations(featured, output_dir="figures")
        
