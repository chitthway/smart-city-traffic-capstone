"""MLflow experiment tracking summary and audit utility for Capstone Part 3."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logger for module-level INFO and WARNING reporting."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )


def export_mlflow_summary(
    mlflow_dir: Path,
    output_json: Path,
    expected_experiment: str = "capstone_part3_traffic_dl",
) -> dict[str, Any]:
    """Read MLflow experiments and runs from mlflow_dir and export a summary JSON."""
    logger.info("Starting MLflow tracking audit from directory: %s", mlflow_dir)

    if not mlflow_dir.exists():
        logger.warning("MLflow directory does not exist yet: %s", mlflow_dir)
        mlflow_dir.mkdir(parents=True, exist_ok=True)

    tracking_uri = mlflow_dir.resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    experiments = client.search_experiments()
    if not experiments:
        logger.warning("No MLflow experiments found under %s", mlflow_dir)

    found_expected_exp = False
    runs_summary: list[dict[str, Any]] = []

    for exp in experiments:
        if exp.name == expected_experiment:
            found_expected_exp = True
        runs = client.search_runs(experiment_ids=[exp.experiment_id])
        logger.info("Experiment '%s' (id=%s) has %d run(s).", exp.name, exp.experiment_id, len(runs))

        for run in runs:
            if run.info.status != "FINISHED":
                logger.warning(
                    "Run %s in experiment '%s' ended with non-FINISHED status: %s",
                    run.info.run_id,
                    exp.name,
                    run.info.status,
                )
            runs_summary.append(
                {
                    "experiment_id": exp.experiment_id,
                    "experiment_name": exp.name,
                    "run_id": run.info.run_id,
                    "status": run.info.status,
                    "params": dict(run.data.params),
                    "metrics": dict(run.data.metrics),
                    "artifact_uri": run.info.artifact_uri,
                }
            )

    if not found_expected_exp:
        logger.warning("Expected experiment '%s' was not found.", expected_experiment)

    payload: dict[str, Any] = {
        "task": "Task 4: MLflow Experiment Tracking",
        "selected_technique": "MLflow for Experiment Tracking",
        "tracking_uri": tracking_uri,
        "total_experiments": len(experiments),
        "total_runs": len(runs_summary),
        "runs": runs_summary,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved Task 4 MLflow tracking summary to: %s", output_json)
    return payload


def main() -> None:
    configure_logging()
    default_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Export MLflow experiment tracking summary.")
    parser.add_argument(
        "--mlflow-dir",
        type=Path,
        default=default_root / "mlflow",
        help="Path to MLflow tracking directory.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=default_root / "outputs" / "task4_mlflow_tracking.json",
        help="Destination JSON summary path.",
    )
    args = parser.parse_args()

    payload = export_mlflow_summary(
        mlflow_dir=args.mlflow_dir,
        output_json=args.output_json,
    )
    # Direct CLI output for end user
    print(
        json.dumps(
            {
                "output_json": str(args.output_json),
                "total_experiments": payload["total_experiments"],
                "total_runs": payload["total_runs"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
