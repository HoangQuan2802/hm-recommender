"""Tests for the candidate union and its coverage, on a hand-made example of two queries."""

import duckdb
import pandas as pd
import pytest

from src.retrieval.fusion import coverage, fusion_recall, rank_fusion, to_long, union_candidates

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

# For q1 the sources give: a (model 1), b (model 2, history 1), d (history 2).
def test_an_article_both_sources_agree_on_wins(con):
    # b = 1/62 + 1/61, a = 1/61, d = 1/62
    assert rank_fusion(con, {"model": 1, "history": 1}, k=3) == {"q1": ["b", "a", "d"], "q2": ["c"]}


def test_weights_and_the_constant_change_the_order(con):
    # history weighs 5: b = 1/62 + 5/61, d = 5/62, a = 1/61
    assert rank_fusion(con, {"model": 1, "history": 5}, k=3)["q1"] == ["b", "d", "a"]
    # weight 0 removes a source's say; d then scores 0 and comes last
    assert rank_fusion(con, {"model": 1, "history": 0}, k=3)["q1"] == ["a", "b", "d"]
    # The constant matters. History weighs 1.5, so d (history rank 2) competes with a (model rank 1):
    # with 60: d = 1.5/62 beats a = 1/61; with 0: a = 1/1 beats d = 1.5/2
    weights = {"model": 1, "history": 1.5}
    assert rank_fusion(con, weights, k=3)["q1"] == ["b", "d", "a"]
    assert rank_fusion(con, weights, k=3, rrf_k=0)["q1"] == ["b", "a", "d"]


def test_fusion_recall_matches_a_hand_computed_example(con):
    weights = {"model": 1, "history": 1}
    # top 1: q1 gets b (1 of its 3 targets), q2 gets c (1 of 2)
    assert fusion_recall(con, TARGETS, weights, k=1) == pytest.approx((1 / 3 + 1 / 2) / 2)
    assert fusion_recall(con, TARGETS, weights, k=3) == pytest.approx((2 / 3 + 1 / 2) / 2)


def test_negative_weights_are_rejected(con):
    with pytest.raises(ValueError):
        rank_fusion(con, {"model": -1})
    with pytest.raises(ValueError):
        rank_fusion(con, {})