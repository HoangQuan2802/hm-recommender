"""Leakage tests for the data pipeline, on a tiny hand-made transaction table.

No H&M data is needed, so these tests can run in CI. Every test builds a table
small enough that the correct answer can be written down by hand, including
purchases placed exactly on the boundaries where leakage would happen.
"""

from datetime import date

import duckdb
import pandas as pd
import pytest

from src.data.sequences import build_sequences, validate_sequences
from src.data.settings import load_data_config

from src.data.features import build_customer_features
from src.data.graph import build_edges, validate_edges

# The real configuration (configs/data.yaml): history starts 2020-03-02, cutoff is 2020-09-02.
CONFIG = load_data_config()

# (customer_id, article_id, purchase date)
PAST_PURCHASES = [
    ("c1", "a3", date(2020, 3, 1)),    # one day before the history window -> excluded
    ("c1", "a1", date(2020, 3, 10)),
    ("c1", "a3", date(2020, 5, 2)),
    ("c1", "a2", date(2020, 5, 2)),
    ("c1", "a2", date(2020, 5, 2)),    # same-day copy -> merged
    ("c1", "cold", date(2020, 6, 1)),  # article without a SASRec index -> excluded
    ("c1", "a1", date(2020, 8, 15)),   # repurchase on another day -> kept
    ("c9", "a1", date(2020, 4, 1)),    # customer outside the sample -> excluded
]
FUTURE_PURCHASES = [
    ("c1", "a2", date(2020, 9, 2)),    # exactly on the cutoff -> must never be seen
    ("c1", "a3", date(2020, 9, 10)),
    ("c2", "a1", date(2020, 9, 20)),
]

def make_connection(purchases: list[tuple], **tables: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    """Create an in-memory database holding the given purchases and lookup tables.

    Args:
        purchases: Rows of (customer_id, article_id, t_dat).
        **tables: Extra tables; each keyword becomes a table name.

    Returns:
        A connection with a ``transactions`` table and one table per keyword.
    """
    con = duckdb.connect()
    transactions = pd.DataFrame(purchases, columns=["customer_id", "article_id", "t_dat"])
    # Purchases from the cutoff onwards are far more expensive, so a leak would move the average price.
    transactions["price"] = [0.02 if day < date(2020, 9, 2) else 0.99 for day in transactions["t_dat"]]
    frames = {"transactions": transactions, **tables}
    for name, frame in frames.items():
        con.register("frame_view", frame)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM frame_view")
        con.unregister("frame_view")
    return con


def sequences_for(purchases: list[tuple]) -> pd.DataFrame:
    """Run the sequence builder on a tiny data set with two sample customers and three warm articles."""
    con = make_connection(
        purchases,
        customer_index=pd.DataFrame({"customer_id": ["c1", "c2"], "customer_idx": [0, 1]}),
        sasrec_items=pd.DataFrame({"article_id": ["a1", "a2", "a3"], "sasrec_idx": [1, 2, 3]}),
    )
    return build_sequences(con, CONFIG)

def test_sequence_follows_the_rules():
    sequences = sequences_for(PAST_PURCHASES)
    # Only c1 has a sequence: c2 bought nothing before the cutoff, c9 is not sampled.
    assert sequences["customer_idx"].tolist() == [0]
    # a1 (03-10), then a2, a3 (same day, ordered by article_id, copy merged), then a1 again.
    assert list(sequences["item_sequence"].iloc[0]) == [1, 2, 3, 1]


def test_future_purchases_do_not_change_the_sequences():
    # The strongest leakage check: adding later purchases must change nothing at all.
    without_future = sequences_for(PAST_PURCHASES)
    with_future = sequences_for(PAST_PURCHASES + FUTURE_PURCHASES)
    assert with_future["customer_idx"].tolist() == without_future["customer_idx"].tolist()
    assert list(with_future["item_sequence"].iloc[0]) == list(without_future["item_sequence"].iloc[0])


def test_validation_rejects_a_date_on_the_cutoff():
    leaked = pd.DataFrame(
        {"customer_idx": [0], "item_sequence": [[1]], "date_sequence": [[pd.Timestamp("2020-09-02")]]}
    )
    with pytest.raises(ValueError, match="cutoff"):
        validate_sequences(leaked, CONFIG, n_sasrec_items=3)

def connection_for_edges(purchases: list[tuple]) -> duckdb.DuckDBPyConnection:
    """Database for the graph tests: two sample customers, four articles (including a non-warm one)."""
    return make_connection(
        purchases,
        customer_index=pd.DataFrame({"customer_id": ["c1", "c2"], "customer_idx": [0, 1]}),
        article_index=pd.DataFrame({"article_id": ["a1", "a2", "a3", "cold"], "article_idx": [0, 1, 2, 3]}),
    )


def test_edges_follow_the_rules():
    edges = build_edges(connection_for_edges(PAST_PURCHASES), CONFIG)
    # c1 only (c9 is not sampled, c2 has no past purchase). One edge per article,
    # including the non-warm one. n_days counts different days, not rows:
    # a1 on 03-10 and 08-15 -> 2; a2 twice on 05-02 -> 1; a3 on 05-02 (03-01 is too old) -> 1.
    assert edges[["customer_idx", "article_idx", "n_days"]].values.tolist() == [
        [0, 0, 2],
        [0, 1, 1],
        [0, 2, 1],
        [0, 3, 1],
    ]


def test_future_purchases_do_not_change_the_edges():
    without_future = build_edges(connection_for_edges(PAST_PURCHASES), CONFIG)
    with_future = build_edges(connection_for_edges(PAST_PURCHASES + FUTURE_PURCHASES), CONFIG)
    pd.testing.assert_frame_equal(with_future, without_future)


def test_edge_validation_rejects_a_leaked_purchase_day():
    con = connection_for_edges(PAST_PURCHASES + FUTURE_PURCHASES)
    edges = build_edges(con, CONFIG)
    edges.loc[0, "n_days"] += 1  # as if one later purchase had been counted
    with pytest.raises(ValueError, match="training cutoff"):
        validate_edges(con, edges, CONFIG, n_customers=2, n_articles=4)

def customer_features_for(purchases: list[tuple], cutoff: date) -> pd.DataFrame:
    """Compute features of customers c1 and c2 over a 184-day window ending at the cutoff."""
    con = make_connection(
        purchases,
        customers=pd.DataFrame(
            {"customer_id": ["c1", "c2"], "age": [30, None], "fashion_news_frequency": ["Regularly", "NONE"]}
        ),
        feature_customers=pd.DataFrame({"customer_id": ["c1", "c2"]}),
    )
    return build_customer_features(con, cutoff, lookback_days=184).set_index("customer_id")


def test_customer_features_use_only_the_past():
    cutoff = date(2020, 9, 2)
    without_future = customer_features_for(PAST_PURCHASES, cutoff)
    with_future = customer_features_for(PAST_PURCHASES + FUTURE_PURCHASES, cutoff)
    pd.testing.assert_frame_equal(with_future, without_future)

    c1 = with_future.loc["c1"]
    # The 184 days before 09-02 start on 03-02, so the 03-01 purchase is out: 6 rows remain.
    assert c1["n_purchases"] == 6
    assert c1["n_shopping_days"] == 4  # 03-10, 05-02, 06-01, 08-15
    assert c1["days_since_last"] == 18  # from 08-15 to 09-02
    assert c1["avg_price"] == pytest.approx(0.02)  # the expensive later purchases are not included


def test_customer_without_history_is_kept_with_missing_values():
    c2 = customer_features_for(PAST_PURCHASES, date(2020, 9, 2)).loc["c2"]
    assert c2["n_purchases"] == 0
    assert c2["has_history"] == 0
    assert pd.isna(c2["days_since_last"])  # missing, not 0: 0 would mean "bought today"
    assert c2["age_missing"] == 1
    assert c2["receives_news"] == 0


def test_a_later_cutoff_sees_the_newer_purchases():
    purchases = PAST_PURCHASES + FUTURE_PURCHASES
    later = customer_features_for(purchases, date(2020, 9, 9)).loc["c1"]
    assert later["days_since_last"] == 7  # the 09-02 purchase is now in the past