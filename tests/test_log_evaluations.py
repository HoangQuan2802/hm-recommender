"""Tests for copying evaluation reports into MLflow, with a small hand-written report."""

import json

import mlflow
import pytest

from src.tracking.log_evaluations import EXPERIMENT_NAME, log_evaluations, metrics_by_system


def row(system: str, group: str, recall: float, n_queries: int = 10) -> dict:
    """One row of a report."""
    return {"system": system, "group": group, "n_queries": n_queries, "recall@10": recall}


RESULTS = [
    row("sasrec", "all", 0.1),
    row("sasrec", "warm", 0.2, 4),
    row("sasrec (covered)", "all", 0.3, 8),
    row("popularity", "all", 0.4),
]


def write_report(folder, period: str, created: str = "2026-01-01T00:00:00+00:00") -> None:
    """Save a report file as the evaluation command would."""
    report = {"created_at_utc": created, "period": period, "cutoff": "2020-09-09", "results": RESULTS}
    (folder / f"evaluation_{period}.json").write_text(json.dumps(report))


@pytest.fixture
def project(tmp_path):
    """An empty report folder, MLflow database and file store."""
    reports = tmp_path / "reports"
    reports.mkdir()
    previous = mlflow.get_tracking_uri()
    yield {
        "reports_dir": reports,
        "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        "artifact_root": (tmp_path / "mlruns").as_uri(),
    }
    mlflow.set_tracking_uri(previous)


def runs_by_name() -> dict:
    """All runs of the experiment, grouped by run name."""
    grouped: dict = {}
    for run in mlflow.search_runs(experiment_names=[EXPERIMENT_NAME], output_format="list"):
        grouped.setdefault(run.info.run_name, []).append(run)
    return grouped


def test_headline_cohort_and_covered_numbers_get_different_names():
    systems = metrics_by_system(RESULTS)

    assert set(systems) == {"sasrec", "popularity"}  # "(covered)" is not a system of its own
    assert systems["sasrec"] == {
        "recall_at_10": 0.1, "n_queries": 10.0,
        "warm/recall_at_10": 0.2, "warm/n_queries": 4.0,
        "covered/all/recall_at_10": 0.3, "covered/all/n_queries": 8.0,
    }


def test_one_run_per_system_and_week(project):
    write_report(project["reports_dir"], "validation")
    write_report(project["reports_dir"], "test")

    assert len(log_evaluations(**project)) == 4

    runs = runs_by_name()
    assert set(runs) == {
        "sasrec (validation)", "popularity (validation)", "sasrec (test)", "popularity (test)",
    }
    assert runs["popularity (test)"][0].data.metrics["recall_at_10"] == 0.4


def test_running_again_records_nothing_new(project):
    write_report(project["reports_dir"], "validation")
    log_evaluations(**project)

    assert log_evaluations(**project) == []


def test_new_report_is_recorded_next_to_the_old_one(project):
    write_report(project["reports_dir"], "validation")
    log_evaluations(**project)
    write_report(project["reports_dir"], "validation", created="2026-02-02T00:00:00+00:00")

    assert len(log_evaluations(**project)) == 2
    assert len(runs_by_name()["sasrec (validation)"]) == 2


def test_no_report_is_an_error(project):
    with pytest.raises(FileNotFoundError):
        log_evaluations(**project)