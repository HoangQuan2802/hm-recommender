"""Tests for the customer tables of the ranker on a hand-made purchase history."""

from datetime import date

import duckdb
import pandas as pd
import pytest

from src.ranking.customer_features import build_customer_tables

CUTOFF = date(2020, 9, 2)


@pytest.fixture
def con() -> duckdb.DuckDBPyConnection:
    """Tables for ``c1`` and ``c2`` (with history) and ``new`` (none); ``other`` is not asked for.

    a1 and a2 are two colours of model p1 (a woman's T-shirt), a3 is a child's item.
    """
    connection = duckdb.connect()
    transactions = pd.DataFrame(
        [
            ("c1", "a1", date(2019, 1, 1), 1.0),   # older than 184 days, still history
            ("c1", "a1", date(2020, 8, 23), 2.0),
            ("c1", "a1", date(2020, 8, 23), 2.0),  # second copy on the same day
            ("c1", "a2", date(2020, 8, 30), 4.0),
            ("c1", "a3", date(2020, 9, 2), 9.0),   # on the cutoff: the future
            ("c2", "a3", date(2020, 8, 31), 3.0),
            ("other", "a3", date(2020, 8, 1), 5.0),
        ],
        columns=["customer_id", "article_id", "t_dat", "price"],
    )
    articles = pd.DataFrame({
        "article_id": ["a1", "a2", "a3"],
        "product_code": ["p1", "p1", "p2"],
        "product_type_no": ["255", "255", "300"],
        "index_group_no": ["1", "1", "4"],
    })
    customers = pd.DataFrame({
        "customer_id": ["c1", "c2", "new"], "age": [40, 30, 20], "fashion_news_frequency": ["Regularly", "NONE", "NONE"],
    })
    for name, frame in {"transactions": transactions, "articles": articles, "customers": customers}.items():
        connection.register(name, frame)
    build_customer_tables(connection, ["c1", "c2", "new"], CUTOFF)
    return connection


def rows(con: duckdb.DuckDBPyConnection, sql: str) -> list[tuple]:
    """Run a query and return its rows."""
    return con.execute(sql).fetchall()

def test_every_requested_customer_is_described(con):
    result = rows(con, "SELECT customer_id, n_purchases, has_history FROM customer_ranking_features ORDER BY 1")
    assert result == [("c1", 3, 1), ("c2", 1, 1), ("new", 0, 0)]  # the 2019 purchase is outside the 184 days


def test_article_history_counts_days_before_the_cutoff_only(con):
    result = rows(con, "SELECT customer_id, article_id, times_bought, days_since_bought FROM customer_article_history ORDER BY 2")
    # c1 has no a3 (bought on the cutoff); "other" was not asked for.
    assert result == [("c1", "a1", 2, 10), ("c1", "a2", 1, 3), ("c2", "a3", 1, 2)]


def test_colours_of_one_model_share_a_product_row(con):
    result = rows(con, "SELECT customer_id, product_code, product_purchases FROM customer_product_history ORDER BY 1")
    assert result == [("c1", "p1", 4), ("c2", "p2", 1)]


def test_shares_are_computed_per_customer(con):
    result = rows(con, "SELECT customer_id, product_type_no, type_share FROM customer_type_share ORDER BY 1")
    assert result == [("c1", 255, 1.0), ("c2", 300, 1.0)]
    result = rows(con, "SELECT customer_id, index_group_no, index_share FROM customer_index_share ORDER BY 1")
    assert result == [("c1", 1, 1.0), ("c2", 4, 1.0)]