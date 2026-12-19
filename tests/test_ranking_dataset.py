"""Tests for the join of candidates, features and labels.

The feature tables are written by hand (their builders have their own tests), so each
value in the result can be traced to one input row.
"""

import duckdb
import pandas as pd
import pytest

from src.ranking.dataset import (ARTICLE_FEATURES, CUSTOMER_FEATURES, FEATURE_COLUMNS, SOURCES,
                                 build_ranking_table)
from src.retrieval.fusion import union_candidates

QUERIES = pd.DataFrame({"query_id": ["q1", "q2"], "customer_id": ["c1", "new"]})
TARGETS = pd.DataFrame({"query_id": ["q1", "q1", "q2"], "article_id": ["a1", "unfound", "a2"]})


def create(con: duckdb.DuckDBPyConnection, name: str, frame: pd.DataFrame) -> None:
    """Store a DataFrame as a table."""
    con.register("frame_view", frame)
    con.execute(f"CREATE TABLE {name} AS SELECT * FROM frame_view")
    con.unregister("frame_view")


@pytest.fixture
def con() -> duckdb.DuckDBPyConnection:
    """Two queries: ``q1`` of a returning customer, ``q2`` of a new one."""
    connection = duckdb.connect()
    sources = {name: {} for name in SOURCES}
    sources["sasrec"] = {"q1": ["a1", "a2"]}
    sources["popularity"] = {"q1": ["a1"], "q2": ["a1", "a2"]}
    union_candidates(connection, sources)

    article = pd.DataFrame({"article_id": ["a1", "a2"], **{name: [1, 2] for name in ARTICLE_FEATURES}})
    article["avg_price_4w"] = [3.0, 6.0]
    create(connection, "article_ranking_features", article)
    customer = pd.DataFrame({"customer_id": ["c1", "new"], **{name: [5, 0] for name in CUSTOMER_FEATURES}})
    customer["avg_price"] = [2.0, None]
    create(connection, "customer_ranking_features", customer)
    create(connection, "articles", pd.DataFrame({"article_id": ["a1", "a2"], "product_code": ["p1", "p2"]}))
    create(connection, "customer_article_history", pd.DataFrame(
        {"customer_id": ["c1"], "article_id": ["a1"], "times_bought": [2], "days_since_bought": [10]}))
    create(connection, "customer_product_history", pd.DataFrame(
        {"customer_id": ["c1"], "product_code": ["p2"], "product_purchases": [4]}))
    create(connection, "customer_type_share", pd.DataFrame(
        {"customer_id": ["c1"], "product_type_no": [1], "type_share": [0.75]}))
    create(connection, "customer_index_share", pd.DataFrame(
        {"customer_id": ["c1"], "index_group_no": [2], "index_share": [0.25]}))
    return connection


def result(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The ranking table indexed by (query, article)."""
    return con.execute("SELECT * FROM ranking_rows").df().set_index(["query_id", "article_id"]).sort_index()

def test_one_row_per_candidate_with_every_feature(con):
    build_ranking_table(con, QUERIES, TARGETS)
    table = result(con)
    assert table.index.tolist() == [("q1", "a1"), ("q1", "a2"), ("q2", "a1"), ("q2", "a2")]
    assert set(table.columns) == {*FEATURE_COLUMNS, "label"}


def test_label_marks_bought_candidates_only(con):
    build_ranking_table(con, QUERIES, TARGETS)
    assert result(con)["label"].tolist() == [1, 0, 0, 1]  # "unfound" is not a candidate, so it adds no row


def test_each_feature_comes_from_the_right_customer_and_article(con):
    build_ranking_table(con, QUERIES, TARGETS)
    table = result(con)
    bought = table.loc[("q1", "a1")]
    assert (bought["sasrec_rank"], bought["popularity_rank"], bought["n_sources"]) == (1, 1, 2)
    assert (bought["times_bought"], bought["days_since_bought"], bought["type_share"]) == (2, 10, 0.75)
    assert bought["price_ratio"] == pytest.approx(1.5)  # article 3.0, customer usually pays 2.0
    other = table.loc[("q1", "a2")]
    assert (other["times_bought"], other["product_purchases"], other["index_share"]) == (0, 4, 0.25)
    assert pd.isna(other["popularity_rank"]) and pd.isna(other["days_since_bought"])


def test_a_new_customer_gets_zero_history_and_no_price_ratio(con):
    build_ranking_table(con, QUERIES, TARGETS)
    new = result(con).loc["q2"]
    assert new["times_bought"].tolist() == [0, 0]
    assert new["type_share"].tolist() == [0, 0]
    assert new["price_ratio"].isna().all()


def test_without_targets_there_is_no_label(con):
    build_ranking_table(con, QUERIES)
    assert "label" not in result(con).columns