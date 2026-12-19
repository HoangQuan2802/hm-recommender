"""Record the results of the week comparisons in MLflow.

The reports written by ``src.evaluation.compare`` stay the source of truth. This
module only copies their numbers into MLflow, so that systems and weeks can be
sorted and compared in the same place as the models. Nothing is evaluated again.

One run is created per system and week, for example ``xgbranker (test)``. Metrics
over all queries are named ``recall_at_10``; metrics of a user cohort are named
``warm/recall_at_10``; rows restricted to the queries a system covers are named
``covered/all/recall_at_10``. A run is tagged with the time its report was written,
so recording twice creates nothing new.

Input:  ``reports/evaluation_validation.json`` and ``reports/evaluation_test.json``.
Output: experiment ``hm-recommender-evaluation`` in ``mlflow.db``.

Usage (from the project root):
    python -m src.tracking.log_evaluations
"""

import json
import logging
from pathlib import Path

import mlflow

from src.config import PROJECT_ROOT
from src.tracking.log_models import ARTIFACT_ROOT, TRACKING_URI, metric_name

logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "hm-recommender-evaluation"
REPORTS_DIR = PROJECT_ROOT / "reports"
COVERED_SUFFIX = " (covered)"
NOT_METRICS = ("system", "group", "n_queries")


def metrics_by_system(results: list[dict]) -> dict[str, dict[str, float]]:
    """Turn the rows of a report into one set of metrics per system.

    Args:
        results: Rows with ``system``, ``group``, ``n_queries`` and the metrics.

    Returns:
        System name to ``{metric name: value}``. A ``<system> (covered)`` row is
        filed under its system with the prefix ``covered/``.
    """
    systems: dict[str, dict[str, float]] = {}
    for row in results:
        name, group = row["system"], row["group"]
        covered = name.endswith(COVERED_SUFFIX)
        name = name.removesuffix(COVERED_SUFFIX)
        prefix = "covered/" if covered else ""
        if covered or group != "all":  # the headline numbers keep their plain names
            prefix += f"{group}/"
        metrics = systems.setdefault(name, {})
        for column, value in row.items():
            if column not in NOT_METRICS:
                metrics[prefix + metric_name(column)] = float(value)
        metrics[prefix + "n_queries"] = float(row["n_queries"])
    return systems


def log_report(path: Path, experiment_id: str) -> list[str]:
    """Create the runs of one report, skipping the ones recorded before.

    Args:
        path: Report file.
        experiment_id: MLflow experiment that receives the runs.

    Returns:
        IDs of the runs created now.
    """
    report = json.loads(path.read_text(encoding="utf-8"))
    period, created = report["period"], report["created_at_utc"]
    run_ids = []
    for system, metrics in metrics_by_system(report["results"]).items():
        existing = mlflow.search_runs(
            [experiment_id],
            filter_string=(
                f"tags.system = '{system}' and tags.period = '{period}' "
                f"and tags.report_created_at_utc = '{created}' and attributes.status = 'FINISHED'"
            ),
            output_format="list",
        )
        if existing:
            logger.info("Skip %s (%s): already recorded", system, period)
            continue
        with mlflow.start_run(experiment_id=experiment_id, run_name=f"{system} ({period})") as run:
            mlflow.set_tags({"system": system, "period": period, "report_created_at_utc": created})
            mlflow.log_params({"cutoff": report["cutoff"], "report": path.name})
            mlflow.log_metrics(metrics)
        logger.info("Recorded %s (%s)", system, period)
        run_ids.append(run.info.run_id)
    return run_ids


def log_evaluations(
    reports_dir: Path = REPORTS_DIR,
    tracking_uri: str = TRACKING_URI,
    artifact_root: str = ARTIFACT_ROOT,
) -> list[str]:
    """Record every report found in the folder.

    Args:
        reports_dir: Folder with the report files.
        tracking_uri: MLflow database.
        artifact_root: File store of the experiment (used when it is created).

    Returns:
        IDs of the runs created now.

    Raises:
        FileNotFoundError: If there is no report yet.
    """
    paths = sorted(reports_dir.glob("evaluation_*.json"))
    if not paths:
        raise FileNotFoundError("No report found; run `python -m src.evaluation.compare` first")

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    experiment_id = (
        experiment.experiment_id if experiment
        else mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=artifact_root)
    )
    return [run_id for path in paths for run_id in log_report(path, experiment_id)]


def main() -> None:
    """Command line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log_evaluations()


if __name__ == "__main__":
    main()