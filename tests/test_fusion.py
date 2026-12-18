"""Tests for the candidate union and its coverage, on a hand-made example of two queries."""

import duckdb
import pandas as pd
import pytest

from src.retrieval.fusion import coverage, to_long, union_candidates

SOURCES = {
    "model": {"q1": ["a", "b"], "q2": ["c"]},
    "history": {"q1": ["b", "d"]},  # nothing to offer for q2
}
# q1 bought a, b, x (x is proposed by nobody); q2 bought y (nobody) and c.
TARGETS = pd.DataFrame({"query_id": ["q1", "q1", "q1", "q2", "q2"], "article_id": ["a", "b", "x", "y", "c"]})


@pytest.fixture
def con() -> duckdb.DuckDBPyConnection:
    """Connection holding the candidate table of the two sources."""
    connection = duckdb.connect()
    union_candidates(connection, SOURCES)
    return connection

def test_long_table_numbers_each_list_from_one():
    table = to_long({"q1": ["a", "b"], "empty": [], "q2": ["c"]})
    assert table.values.tolist() == [["q1", "a", 1], ["q1", "b", 2], ["q2", "c", 1]]


def test_each_pair_appears_once_with_its_rank_in_every_source(con):
    rows = con.execute(
        "SELECT query_id, article_id, model_rank, history_rank FROM candidates ORDER BY query_id, article_id"
    ).fetchall()
    assert rows == [("q1", "a", 1, None), ("q1", "b", 2, 1), ("q1", "d", None, 2), ("q2", "c", 1, None)]

def test_coverage_matches_a_hand_computed_example(con):
    result = coverage(con, TARGETS, ["model", "history"]).set_index("source")
    # model finds 2 of 3 for q1 and 1 of 2 for q2; history finds 1 of 3 and 0 of 2.
    assert result.loc["model", "recall"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    assert result.loc["history", "recall"] == pytest.approx((1 / 3) / 2)
    assert result.loc["union_all", "recall"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    assert result["candidates"].tolist() == [1.5, 1.0, 2.0]  # rows per query
    # "a" and "c" are found by the model alone; "b" by both.
    assert result.loc["model", "only_here"] == 2
    assert result.loc["history", "only_here"] == 0


def test_source_names_must_be_plain_identifiers():
    connection = duckdb.connect()
    with pytest.raises(ValueError):
        union_candidates(connection, {})
    with pytest.raises(ValueError):
        union_candidates(connection, {"bad name": {"q1": ["a"]}})