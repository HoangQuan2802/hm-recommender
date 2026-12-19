"""Tests for recording the models in MLflow, on tiny fake models in a temporary folder."""

import json

import mlflow
import pytest

from src.tracking.log_models import EXPERIMENT_NAME, log_models


@pytest.fixture
def project(tmp_path):
    """Three fake saved models, plus an empty MLflow database and file store."""
    artifacts = tmp_path / "artifacts"
    for name, model_file in [("sasrec", "model.pt"), ("graphsage", "model.pt"), ("ranker", "model.json")]:
        folder = artifacts / name
        folder.mkdir(parents=True)
        (folder / model_file).write_text(f"weights of {name}")
        manifest = {"created_at_utc": "2026-01-01T00:00:00+00:00", "inputs": {"settings": {"seed": 42}}}
        if name == "ranker":
            manifest["summary"] = {"validation_ndcg@10": 0.25}
        else:
            manifest["best_holdout_scores"] = {"recall": 0.5}
            history = [{"epoch": 1, "train_loss": 2.0}, {"epoch": 2, "train_loss": 1.0}]
            (folder / "history.json").write_text(json.dumps(history))
        (folder / "manifest.json").write_text(json.dumps(manifest))

    previous = mlflow.get_tracking_uri()
    yield {
        "artifacts_dir": artifacts,
        "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        "artifact_root": (tmp_path / "mlruns").as_uri(),
    }
    mlflow.set_tracking_uri(previous)  # do not leave other code pointing at a deleted database


def runs_by_name() -> dict:
    """All runs of the experiment, grouped by model name."""
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT_NAME], output_format="list")
    grouped: dict = {}
    for run in runs:
        grouped.setdefault(run.info.run_name, []).append(run)
    return grouped


def test_each_model_gets_one_run_with_its_record(project):
    run_ids = log_models(**project)

    runs = runs_by_name()
    assert len(run_ids) == 3
    assert set(runs) == {"sasrec", "graphsage", "ranker"}
    sasrec = runs["sasrec"][0]
    assert sasrec.data.params["seed"] == "42"
    assert sasrec.data.metrics["best_recall"] == 0.5
    assert runs["ranker"][0].data.metrics["validation_ndcg_at_10"] == 0.25  # "@" replaced

    client = mlflow.MlflowClient()
    curve = client.get_metric_history(sasrec.info.run_id, "train_loss")
    assert [(m.step, m.value) for m in curve] == [(1, 2.0), (2, 1.0)]
    files = {f.path for f in client.list_artifacts(sasrec.info.run_id, "model")}
    assert "model/model.pt" in files


def test_running_again_records_nothing_new(project):
    log_models(**project)

    assert log_models(**project) == []
    assert all(len(runs) == 1 for runs in runs_by_name().values())


def test_retrained_model_gets_a_new_run_and_keeps_the_old_one(project):
    log_models(**project)
    (project["artifacts_dir"] / "sasrec" / "model.pt").write_text("new weights")

    assert len(log_models(**project)) == 1
    assert len(runs_by_name()["sasrec"]) == 2


def test_failed_run_does_not_block_a_retry(project, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(mlflow, "log_artifacts", fail)
        with pytest.raises(OSError):
            log_models(**project)

    assert len(log_models(**project)) == 3


def test_missing_model_records_nothing(project):
    (project["artifacts_dir"] / "ranker" / "model.json").unlink()

    with pytest.raises(FileNotFoundError, match="ranker"):
        log_models(**project)
    assert not (project["artifacts_dir"].parent / "mlflow.db").exists()