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
    frames = {"transactions": pd.DataFrame(purchases, columns=["customer_id", "article_id", "t_dat"]), **tables}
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