"""Tests for the repurchase candidates: which past purchases are offered and in what order."""

from datetime import date

import duckdb
import pandas as pd
import pytest

from src.retrieval.repurchase import repurchase_candidates

CUTOFF = date(2020, 9, 9)  # with 4 weeks of lookback, "on sale" means sold since 08-12


@pytest.fixture
def con() -> duckdb.DuckDBPyConnection:
    """Customer c1 with a history that exercises every ordering and filtering rule."""
    connection = duckdb.connect()
    frame = pd.DataFrame(
        [
            ("c1", "b", date(2020, 8, 30)),
            ("c1", "a", date(2020, 8, 30)),  # same day as b, both bought once: by article_id
            ("c1", "c", date(2020, 8, 1)),
            ("c1", "c", date(2020, 8, 30)),  # same day too, but bought on two days: first
            ("c1", "d", date(2020, 9, 1)),   # most recent purchase
            ("c1", "d", date(2020, 9, 1)),   # second copy on the same day: still one entry
            ("c1", "old", date(2020, 8, 20)),
            ("c1", "gone", date(2020, 6, 1)),   # nobody bought it since 08-12: not on sale
            ("c1", "old", date(2020, 9, 9)),  # on the cutoff: must not move "old" to the front
            ("c2", "gone", date(2020, 6, 1)),   # c2 has nothing left to offer
            ("c9", "a", date(2020, 9, 2)),      # not asked for
        ],
        columns=["customer_id", "article_id", "t_dat"],
    )
    connection.register("frame_view", frame)
    connection.execute("CREATE TABLE transactions AS SELECT * FROM frame_view")
    connection.unregister("frame_view")
    return connection

def test_newest_first_then_more_days_then_article_id(con):
    result = repurchase_candidates(con, ["c1"], CUTOFF, catalog_lookback_weeks=4)
    assert result == {"c1": ["d", "c", "a", "b", "old"]}


def test_customers_with_nothing_to_offer_are_absent(con):
    result = repurchase_candidates(con, ["c1", "c2", "nobody"], CUTOFF, catalog_lookback_weeks=4)
    assert set(result) == {"c1"}


def test_the_list_is_cut_at_k(con):
    assert repurchase_candidates(con, ["c1"], CUTOFF, catalog_lookback_weeks=4, k=2) == {"c1": ["d", "c"]}