"""Record the three trained models in MLflow without training them again.

The training commands already save everything that describes a run: the settings and
results in ``manifest.json``, the learning curve in ``history.json`` and the weights.
This module copies that record into MLflow, so the models can be listed and compared
in one place while the frozen models stay exactly as they are.

One run is created per model. It is tagged with the SHA-256 of the model file, so
running the module again does not create duplicates, while a retrained model (a new
file) gets a new run and the old one is kept.

Input:  ``artifacts/sasrec``, ``artifacts/graphsage`` and ``artifacts/ranker``.
Output: ``mlflow.db`` (runs, parameters, metrics) and ``mlruns/`` (copied files),
        both local and ignored by git.

Usage (from the project root):
    python -m src.tracking.log_models
    python -m mlflow ui --backend-store-uri sqlite:///mlflow.db    # then open http://127.0.0.1:5000
"""

import hashlib
import json
import logging
from pathlib import Path

import mlflow

from src.config import ARTIFACTS_DIR, PROJECT_ROOT

logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "hm-recommender"
TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_ROOT = (PROJECT_ROOT / "mlruns").as_uri()
# Folder name inside artifacts/ -> file that holds the trained weights or trees.
MODEL_FILES = {"sasrec": "model.pt", "graphsage": "model.pt", "ranker": "model.json"}


def file_sha256(path: Path) -> str:
    """Fingerprint a file from its content.

    Args:
        path: File to read.

    Returns:
        Hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):  # 1 MiB at a time
            digest.update(block)
    return digest.hexdigest()


def metric_name(name: str) -> str:
    """Make a metric name acceptable to MLflow, which does not allow ``@``."""
    return name.replace("@", "_at_")


def read_run(model_dir: Path) -> tuple[dict, dict[str, float], list[dict]]:
    """Collect what one saved model says about its training.

    Args:
        model_dir: Folder of the model inside ``artifacts/``.

    Returns:
        Parameters, final metrics, and one row per epoch (empty for the ranker,
        whose manifest has no learning curve).
    """
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    params = dict(manifest["inputs"]["settings"])
    for key in ("torch_version", "xgboost_version", "device"):
        if key in manifest:
            params[key] = manifest[key]

    # The neural models and the ranker store their results under different keys.
    results = {f"best_{name}": value for name, value in manifest.get("best_holdout_scores", {}).items()}
    results.update(manifest.get("summary", {}))
    for key in ("best_epoch", "epochs_run"):
        if key in manifest:
            results[key] = manifest[key]

    history_path = model_dir / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    return params, {metric_name(k): float(v) for k, v in results.items()}, history


def log_model(name: str, model_dir: Path, experiment_id: str) -> str | None:
    """Create the MLflow run of one model, unless this exact model is already recorded.

    Args:
        name: Model name, used as run name.
        model_dir: Folder of the model inside ``artifacts/``.
        experiment_id: MLflow experiment that receives the run.

    Returns:
        The new run ID, or None when the model was recorded before.
    """
    fingerprint = file_sha256(model_dir / MODEL_FILES[name])
    # Only finished runs count: a run that crashed halfway must not block a retry.
    existing = mlflow.search_runs(
        [experiment_id],
        filter_string=f"tags.model_sha256 = '{fingerprint}' and attributes.status = 'FINISHED'",
        output_format="list",
    )
    if existing:
        logger.info("Skip %s: this model is already recorded", name)
        return None

    params, metrics, history = read_run(model_dir)
    trained_at = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))["created_at_utc"]
    with mlflow.start_run(experiment_id=experiment_id, run_name=name) as run:
        # The run is recorded after the fact, so the real training time is kept as a tag.
        mlflow.set_tags({"model": name, "model_sha256": fingerprint, "trained_at_utc": trained_at})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for row in history:
            mlflow.log_metrics(
                {metric_name(k): float(v) for k, v in row.items() if k != "epoch"}, step=row["epoch"]
            )
        mlflow.log_artifacts(str(model_dir), artifact_path="model")
    logger.info("Recorded %s (run %s)", name, run.info.run_id)
    return run.info.run_id


def log_models(
    artifacts_dir: Path = ARTIFACTS_DIR,
    tracking_uri: str = TRACKING_URI,
    artifact_root: str = ARTIFACT_ROOT,
) -> list[str]:
    """Record every trained model that is not recorded yet.

    Args:
        artifacts_dir: Folder with one sub-folder per model.
        tracking_uri: MLflow database.
        artifact_root: Where MLflow copies the files (used when the experiment is created).

    Returns:
        IDs of the runs created now.

    Raises:
        FileNotFoundError: If a model has not been trained yet.
    """
    missing = [name for name, file in MODEL_FILES.items() if not (artifacts_dir / name / file).exists()]
    if missing:  # checked first, so that nothing is half recorded
        raise FileNotFoundError(f"Train these models first: {', '.join(missing)}")

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    experiment_id = (
        experiment.experiment_id if experiment
        else mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=artifact_root)
    )
    run_ids = [log_model(name, artifacts_dir / name, experiment_id) for name in MODEL_FILES]
    return [run_id for run_id in run_ids if run_id]


def main() -> None:
    """Command line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log_models()


if __name__ == "__main__":
    main()