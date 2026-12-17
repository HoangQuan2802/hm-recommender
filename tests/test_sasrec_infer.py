"""Tests for serving SASRec: customer histories, the catalog and the recommendation lists.

The data puts purchases exactly on the cutoff and on the edges of the catalog window,
where leakage or off-by-one mistakes would happen.
"""

from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest
import torch

from src.models.sasrec import SASRec
from src.models.sasrec_infer import build_query_histories, catalog_mask, recommend

CUTOFF = date(2020, 9, 9)
N_ITEMS = 6

# Articles a1..a6 are warm items 1..6; "cold" is not a SASRec item.
SASREC_ITEMS = pd.DataFrame({"article_id": [f"a{i}" for i in range(1, 7)], "sasrec_idx": range(1, 7)})

# (customer_id, article_id, purchase date)
PAST_PURCHASES = [
    ("c1", "a2", date(2020, 8, 1)),
    ("c1", "a3", date(2020, 8, 20)),
    ("c1", "a1", date(2020, 8, 20)),    # same day as a3: ordered by article_id -> a1 first
    ("c1", "a1", date(2020, 8, 20)),    # same-day copy -> merged
    ("c1", "cold", date(2020, 8, 25)),  # not a SASRec item -> excluded
    ("c1", "a4", date(2020, 9, 1)),
    ("c2", "cold", date(2020, 8, 10)),  # only a non-SASRec item -> no history at all
    ("c4", "a1", date(2020, 7, 1)),     # six different days, to test the length limit
    ("c4", "a2", date(2020, 7, 2)),
    ("c4", "a3", date(2020, 7, 3)),
    ("c4", "a4", date(2020, 7, 4)),
    ("c4", "a5", date(2020, 7, 5)),
    ("c4", "a6", date(2020, 7, 6)),
    ("c5", "a5", date(2020, 8, 11)),    # one day before the 4-week catalog window
    ("c5", "a6", date(2020, 8, 12)),    # first day of the catalog window
]
FUTURE_PURCHASES = [
    ("c1", "a5", date(2020, 9, 9)),     # exactly on the cutoff -> must never be seen
    ("c1", "a6", date(2020, 9, 12)),
    ("c2", "a1", date(2020, 9, 10)),
]

def make_connection(purchases: list[tuple]) -> duckdb.DuckDBPyConnection:
    """Create an in-memory database with the ``transactions`` and ``sasrec_items`` tables."""
    con = duckdb.connect()
    frames = {
        "transactions": pd.DataFrame(purchases, columns=["customer_id", "article_id", "t_dat"]),
        "sasrec_items": SASREC_ITEMS,
    }
    for name, frame in frames.items():
        con.register("frame_view", frame)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM frame_view")
        con.unregister("frame_view")
    return con


def histories_for(purchases: list[tuple], max_len: int = 50) -> dict[str, list[int]]:
    """Histories of customers c1, c2, c4 (c3 is not asked for), as plain lists."""
    result = build_query_histories(make_connection(purchases), ["c1", "c2", "c4"], CUTOFF, max_len)
    return {customer: items.tolist() for customer, items in result.items()}

def test_history_follows_the_rules():
    histories = histories_for(PAST_PURCHASES)
    # c1: a2 (08-01), then a1 and a3 (same day, by article_id, copy merged), then a4. No "cold".
    assert histories["c1"] == [2, 1, 3, 4]
    # c2 only bought an item SASRec does not know, so there is no history.
    assert "c2" not in histories
    assert set(histories) == {"c1", "c4"}


def test_history_keeps_only_the_newest_items():
    assert histories_for(PAST_PURCHASES, max_len=3)["c4"] == [4, 5, 6]


def test_purchases_from_the_cutoff_onwards_are_never_used():
    # Adding later purchases (one exactly on the cutoff day) must change nothing at all.
    assert histories_for(PAST_PURCHASES + FUTURE_PURCHASES) == histories_for(PAST_PURCHASES)


def test_catalog_contains_items_sold_in_the_four_weeks_before_the_cutoff():
    mask = catalog_mask(make_connection(PAST_PURCHASES + FUTURE_PURCHASES), CUTOFF, lookback_weeks=4, n_items=N_ITEMS)
    assert mask.shape == (N_ITEMS + 1,)
    # Window 08-12..09-08: a1, a3 (08-20), a4 (09-01) and a6 (08-12, the first day) are on sale.
    # a2 sold too early, a5 sold the day before the window (and on the cutoff day), nothing at index 0.
    assert np.flatnonzero(mask).tolist() == [1, 3, 4, 6]

@pytest.fixture
def small_model() -> SASRec:
    torch.manual_seed(0)
    return SASRec(N_ITEMS, max_len=4, dim=16, n_blocks=1, n_heads=2)


def test_recommendations_only_contain_allowed_items(small_model):
    histories = {"c1": np.array([2, 1, 3, 4]), "c4": np.array([5, 6])}
    allowed = np.array([False, True, False, True, False, True, False])  # items 1, 3 and 5
    lists = recommend(small_model, histories, allowed, torch.device("cpu"), k=3)
    # With k equal to the number of allowed items, each list is exactly those items.
    assert {customer: sorted(items) for customer, items in lists.items()} == {"c1": [1, 3, 5], "c4": [1, 3, 5]}


def test_customers_without_history_get_no_list(small_model):
    histories = {"c1": np.array([2, 1]), "c2": np.array([], dtype=np.int64)}
    allowed = np.ones(N_ITEMS + 1, dtype=bool)
    allowed[0] = False
    lists = recommend(small_model, histories, allowed, torch.device("cpu"), k=3)
    assert set(lists) == {"c1"}
    assert len(lists["c1"]) == 3 and len(set(lists["c1"])) == 3  # no duplicated items