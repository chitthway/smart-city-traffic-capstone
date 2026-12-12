"""Alerting mechanism for Capstone Part 3 (Task 6.5)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

STATUS_PASS = "PASS / Normal"
STATUS_ALERT = "ALERT / Requires investigation"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure module logging with INFO and WARNING reporting."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )


def _load_monitoring_summary(summary_path: Path) -> dict[str, Any]:
    """Load Task 6.4 monitoring summary JSON safely."""
    if not summary_path.exists():
        logger.warning(
            "Task 6.4 monitoring summary not found at %s; defaulting to alert state.",
            summary_path,
        )
        return {}
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        logger.info("Loaded Task 6.4 monitoring summary from %s.", summary_path)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning(
            "Failed reading Task 6.4 monitoring summary (%s); defaulting to alert state.",
            exc,
        )
        return {}


def evaluate_system_alert_status(monitoring_data: dict[str, Any]) -> dict[str, Any]:
    """Classify system status into 'PASS / Normal' or 'ALERT / Requires investigation'."""
    if not monitoring_data:
        logger.warning(
            "Empty monitoring data; setting system status to '%s'.",
            STATUS_ALERT,
        )
        return {
            "system_status": STATUS_ALERT,
            "reasons": ["Missing or unreadable Task 6.4 monitoring summary"],
            "recommended_action": "Verify Task 6.4 monitoring output and inspect pipeline health.",
        }

    error_drift = (
        monitoring_data.get("prediction_error_drift", {})
        if isinstance(monitoring_data.get("prediction_error_drift"), dict)
        else {}
    )
    feature_drift = (
        monitoring_data.get("feature_distribution_drift", {})
        if isinstance(monitoring_data.get("feature_distribution_drift"), dict)
        else {}
    )

    error_drift_flag = bool(error_drift.get("drift_detected", False))
    feature_drift_flag = bool(feature_drift.get("drift_detected", False))
    overall_alert_flag = bool(monitoring_data.get("overall_drift_alert", False))

    reasons: list[str] = []
    if error_drift_flag:
        reasons.append(
            f"Prediction error drift detected (current_mae={error_drift.get('current_mae')}, "
            f"ratio={error_drift.get('mae_ratio')}; current_rmse={error_drift.get('current_rmse')}, "
            f"ratio={error_drift.get('rmse_ratio')})"
        )
    if feature_drift_flag:
        vol_info = (
            feature_drift.get("traffic_volume", {})
            if isinstance(feature_drift.get("traffic_volume"), dict)
            else {}
        )
        rain_info = (
            feature_drift.get("rain_condition_share", {})
            if isinstance(feature_drift.get("rain_condition_share"), dict)
            else {}
        )
        reasons.append(
            f"Feature distribution drift detected (volume_shift={vol_info.get('relative_shift')}, "
            f"rain_share_shift={rain_info.get('absolute_shift')})"
        )

    if error_drift_flag or feature_drift_flag or overall_alert_flag:
        if not reasons:
            reasons.append("Overall drift alert flagged by Task 6.4 monitoring")
        logger.warning(
            "System status: %s | Triggers: %s",
            STATUS_ALERT,
            "; ".join(reasons),
        )
        recommended_action = (
            "Investigate elevated prediction error and feature/weather drift, "
            "validate incoming corridor telemetry, and trigger retraining review if needed."
        )
        return {
            "system_status": STATUS_ALERT,
            "error_drift_detected": error_drift_flag,
            "feature_drift_detected": feature_drift_flag,
            "reasons": reasons,
            "recommended_action": recommended_action,
        }

    logger.info(
        "System status: %s | Prediction error and feature distributions within thresholds.",
        STATUS_PASS,
    )
    return {
        "system_status": STATUS_PASS,
        "error_drift_detected": False,
        "feature_drift_detected": False,
        "reasons": ["No prediction error drift or feature distribution drift detected"],
        "recommended_action": "Continue routine automated monitoring.",
    }


def run_alerting(
    monitoring_summary_path: Path,
    output_json_path: Path,
) -> dict[str, Any]:
    """Run Task 6.5 alerting evaluation and persist summary JSON."""
    logger.info("Starting Task 6.5 alerting evaluation.")
    mon_data = _load_monitoring_summary(monitoring_summary_path)
    status_report = evaluate_system_alert_status(mon_data)

    alert_payload: dict[str, Any] = {
        "task": "Task 6.5: Alerting",
        "source_monitoring_artifact": str(monitoring_summary_path.name),
        **status_report,
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(alert_payload, indent=2), encoding="utf-8")
    logger.info("Saved Task 6.5 alerting summary to: %s", output_json_path)
    return alert_payload


def main() -> None:
    configure_logging()
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run Task 6.5 alerting evaluation.")
    parser.add_argument(
        "--monitoring-json",
        type=Path,
        default=default_root / "monitoring" / "task6_4_monitoring_summary.json",
        help="Input monitoring summary JSON from Task 6.4.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=default_root / "monitoring" / "task6_5_alerting_summary.json",
        help="Path to write Task 6.5 alerting summary JSON.",
    )
    args = parser.parse_args()
    payload = run_alerting(args.monitoring_json, args.output_json)
    print(f"System Status: {payload['system_status']}")
    print(f"Saved Task 6.5 alerting summary to: {args.output_json}")


if __name__ == "__main__":
    main()
