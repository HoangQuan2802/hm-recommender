"""Tests for the system comparison: the guard around week D and the averaging.

No model or real data is needed: the recommendation lists are written by hand.
"""

import pandas as pd
import pytest

from src.evaluation.compare import evaluate, report_path, summarize_systems

# Three queries: two "warm" customers and one without any history.
QUERIES = pd.DataFrame(
    {"query_id": ["a", "b", "c"], "period": "validation", "cohort": ["warm", "new_no_history", "warm"]}
)
TARGETS = pd.DataFrame({"query_id": ["a", "b", "c"], "article_id": ["x", "y", "w"]})


def recall(table: pd.DataFrame, system: str, group: str) -> float:
    """Read one recall@10 value out of the result table."""
    row = table[(table["system"] == system) & (table["group"] == group)]
    assert len(row) == 1, f"expected one row for {system} / {group}"
    return row["recall@10"].iloc[0]


def test_validation_can_be_scored_again(tmp_path):
    path = report_path("validation", final=False, reports_dir=tmp_path)
    path.write_text("{}")

    assert report_path("validation", final=False, reports_dir=tmp_path) == path


def test_test_week_needs_explicit_confirmation(tmp_path):
    with pytest.raises(RuntimeError, match="--final"):
        report_path("test", final=False, reports_dir=tmp_path)


def test_test_week_is_scored_only_once(tmp_path):
    path = report_path("test", final=True, reports_dir=tmp_path)  # first time: allowed
    path.write_text("{}")

    with pytest.raises(RuntimeError, match="already"):
        report_path("test", final=True, reports_dir=tmp_path)


def test_training_periods_are_not_evaluated(tmp_path):
    with pytest.raises(ValueError):
        report_path("ranker_train", final=False, reports_dir=tmp_path)


def test_unconfirmed_test_run_stops_before_loading_anything(monkeypatch):
    def fail() -> None:
        raise AssertionError("work started before the guard")

    monkeypatch.setattr("src.evaluation.compare.load_data_config", fail)

    with pytest.raises(RuntimeError, match="--final"):
        evaluate("test", final=False)


def test_query_without_a_list_counts_as_zero():
    lists = {"model": {"a": ["x"], "c": ["z"]}}  # "a" hits, "c" misses, "b" has no list

    table = summarize_systems(lists, TARGETS, QUERIES)

    assert recall(table, "model", "all") == pytest.approx(1 / 3)
    assert recall(table, "model", "warm") == pytest.approx(0.5)
    assert recall(table, "model", "new_no_history") == 0.0


def test_covered_view_averages_only_answered_queries():
    lists = {"model": {"a": ["x"], "c": ["z"]}}

    table = summarize_systems(lists, TARGETS, QUERIES)

    assert recall(table, "model (covered)", "all") == pytest.approx(0.5)
    covered = table[table["system"] == "model (covered)"]
    assert set(covered["group"]) == {"all", "warm"}  # the unanswered cohort has no row


def test_full_coverage_has_no_covered_view():
    lists = {"model": {"a": ["x"], "b": ["y"], "c": ["w"]}}

    table = summarize_systems(lists, TARGETS, QUERIES)

    assert set(table["system"]) == {"model"}
    assert recall(table, "model", "all") == 1.0