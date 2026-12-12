"""Model monitoring simulation for Capstone Part 3 (Task 6.4)."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure module logging with INFO and WARNING reporting."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )


def _load_reference_metrics(project_root: Path) -> dict[str, float]:
    """Load baseline reference RMSE/MAE from Task 4 tracking JSON if available."""
    task4_path = project_root / "outputs" / "task4_mlflow_tracking.json"
    ref_mae = 363.7966003417969
    ref_rmse = 567.2327564589337

    if task4_path.exists():
        try:
            data = json.loads(task4_path.read_text(encoding="utf-8"))
            metrics = data.get("metrics", {}) if isinstance(data, dict) else {}
            if isinstance(metrics, dict):
                ref_mae = float(metrics.get("test_mae", ref_mae))
                ref_rmse = float(metrics.get("test_rmse", ref_rmse))
            logger.info("Loaded reference error metrics from %s.", task4_path)
        except Exception as exc:
            logger.warning("Failed reading Task 4 metrics (%s); using defaults.", exc)
    else:
        logger.warning("Task 4 tracking JSON not found at %s; using default reference metrics.", task4_path)

    return {"reference_mae": ref_mae, "reference_rmse": ref_rmse}


def check_prediction_error_drift(
    actuals: list[float],
    predictions: list[float],
    reference_mae: float,
    reference_rmse: float,
    mae_ratio_threshold: float = 1.25,
    rmse_ratio_threshold: float = 1.25,
) -> dict[str, Any]:
    """Evaluate recent prediction error vs. baseline reference error metrics."""
    if not actuals or not predictions or len(actuals) != len(predictions):
        logger.warning("Invalid or mismatched actuals/predictions lengths; skipping error drift calc.")
        return {
            "status": "skipped",
            "drift_detected": False,
            "reason": "Invalid or mismatched lengths",
        }

    n = len(actuals)
    errors = [a - p for a, p in zip(actuals, predictions)]
    current_mae = sum(abs(e) for e in errors) / n
    current_rmse = math.sqrt(sum(e * e for e in errors) / n)

    mae_ratio = current_mae / reference_mae if reference_mae > 0 else 1.0
    rmse_ratio = current_rmse / reference_rmse if reference_rmse > 0 else 1.0
    drift_detected = (mae_ratio >= mae_ratio_threshold) or (rmse_ratio >= rmse_ratio_threshold)

    if drift_detected:
        logger.warning(
            "Prediction error drift detected: current_mae=%.2f (ref=%.2f, ratio=%.2f), "
            "current_rmse=%.2f (ref=%.2f, ratio=%.2f).",
            current_mae,
            reference_mae,
            mae_ratio,
            current_rmse,
            reference_rmse,
            rmse_ratio,
        )
    else:
        logger.info(
            "Prediction error within threshold: current_mae=%.2f (ratio=%.2f), "
            "current_rmse=%.2f (ratio=%.2f).",
            current_mae,
            mae_ratio,
            current_rmse,
            rmse_ratio,
        )

    return {
        "status": "evaluated",
        "drift_detected": drift_detected,
        "sample_count": n,
        "current_mae": round(current_mae, 2),
        "reference_mae": round(reference_mae, 2),
        "mae_ratio": round(mae_ratio, 4),
        "current_rmse": round(current_rmse, 2),
        "reference_rmse": round(reference_rmse, 2),
        "rmse_ratio": round(rmse_ratio, 4),
        "thresholds": {
            "mae_ratio_threshold": mae_ratio_threshold,
            "rmse_ratio_threshold": rmse_ratio_threshold,
        },
    }


def check_feature_distribution_drift(
    ref_volumes: list[float],
    curr_volumes: list[float],
    ref_rain_share: float,
    curr_rain_share: float,
    mean_shift_threshold: float = 0.20,
    rain_share_diff_threshold: float = 0.20,
) -> dict[str, Any]:
    """Compare reference vs. current feature distributions (volume & rain share)."""
    if not ref_volumes or not curr_volumes:
        logger.warning("Empty volume distribution inputs; skipping feature drift check.")
        return {
            "status": "skipped",
            "drift_detected": False,
            "reason": "Empty volume arrays",
        }

    ref_mean = sum(ref_volumes) / len(ref_volumes)
    curr_mean = sum(curr_volumes) / len(curr_volumes)
    rel_mean_shift = abs(curr_mean - ref_mean) / ref_mean if ref_mean > 0 else 0.0
    rain_shift = abs(curr_rain_share - ref_rain_share)

    drift_detected = (rel_mean_shift >= mean_shift_threshold) or (
        rain_shift >= rain_share_diff_threshold
    )

    if drift_detected:
        logger.warning(
            "Feature distribution drift detected: volume_mean_shift=%.2f%% (ref=%.1f, curr=%.1f), "
            "rain_share_shift=%.2f (ref=%.2f, curr=%.2f).",
            rel_mean_shift * 100.0,
            ref_mean,
            curr_mean,
            rain_shift,
            ref_rain_share,
            curr_rain_share,
        )
    else:
        logger.info(
            "Feature distribution stable: volume_mean_shift=%.2f%%, rain_share_shift=%.2f.",
            rel_mean_shift * 100.0,
            rain_shift,
        )

    return {
        "status": "evaluated",
        "drift_detected": drift_detected,
        "traffic_volume": {
            "reference_mean": round(ref_mean, 2),
            "current_mean": round(curr_mean, 2),
            "relative_shift": round(rel_mean_shift, 4),
            "threshold": mean_shift_threshold,
        },
        "rain_condition_share": {
            "reference_share": round(ref_rain_share, 4),
            "current_share": round(curr_rain_share, 4),
            "absolute_shift": round(rain_shift, 4),
            "threshold": rain_share_diff_threshold,
        },
    }


def run_monitoring(project_root: Path, output_json: Path) -> dict[str, Any]:
    """Run simulated Task 6.4 monitoring checks and write summary JSON."""
    logger.info("Running Task 6.4 model monitoring simulation for: %s", project_root)
    refs = _load_reference_metrics(project_root)

    # Simulated recent batch with elevated errors and rain/volume shift to demonstrate alerting
    actuals = [4200.0, 4550.0, 3900.0, 4800.0, 4100.0, 4650.0]
    predictions = [3550.0, 3850.0, 3300.0, 4050.0, 3500.0, 3950.0]
    error_drift = check_prediction_error_drift(
        actuals=actuals,
        predictions=predictions,
        reference_mae=refs["reference_mae"],
        reference_rmse=refs["reference_rmse"],
    )

    ref_volumes = [2600.0, 2950.0, 3200.0, 2800.0, 3100.0, 2750.0]
    curr_volumes = [3500.0, 3850.0, 4100.0, 3700.0, 3950.0, 3600.0]
    feature_drift = check_feature_distribution_drift(
        ref_volumes=ref_volumes,
        curr_volumes=curr_volumes,
        ref_rain_share=0.15,
        curr_rain_share=0.50,
    )

    overall_alert = bool(error_drift.get("drift_detected") or feature_drift.get("drift_detected"))
    summary: dict[str, Any] = {
        "task": "Task 6.4: Monitoring",
        "overall_drift_alert": overall_alert,
        "prediction_error_drift": error_drift,
        "feature_distribution_drift": feature_drift,
        "recommended_action": (
            "Inspect recent weather/volume shifts, log drift alert, and re-evaluate model performance."
            if overall_alert
            else "Continue routine monitoring; model and feature distributions are within thresholds."
        ),
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved Task 6.4 monitoring summary to: %s", output_json)
    return summary


def main() -> None:
    configure_logging()
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run Task 6.4 model monitoring simulation.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=default_root / "monitoring" / "task6_4_monitoring_summary.json",
        help="Path to write Task 6.4 monitoring summary JSON.",
    )
    args = parser.parse_args()
    run_monitoring(default_root, args.output_json)
    print(f"Saved Task 6.4 monitoring summary to: {args.output_json}")


if __name__ == "__main__":
    main()
