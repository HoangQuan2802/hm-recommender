"""Tests for the evaluation queries and targets, on a tiny hand-made transaction table.

Every metric is computed against these targets, so a mistake here would silently
corrupt all later results. The data puts purchases exactly on the period
boundaries, where off-by-one errors happen.

Periods (configs/data.yaml): ranker 09-02..09-08, validation 09-09..09-15,
test 09-16..09-22. A customer with at most 2 earlier shopping days is "few-shot".
"""

from datetime import date

import duckdb
import pandas as pd
import pytest

from src.data.settings import load_data_config
from src.data.temporal_split import build_queries, validate_queries

CONFIG = load_data_config()

# "warm" is the only customer in the training sample.
SAMPLE = ["warm"]

# (customer_id, article_id, purchase date) up to the end of the ranker week.
UNTIL_RANKER_WEEK = [
    ("warm", "a1", date(2020, 8, 1)),
    ("warm", "a2", date(2020, 9, 3)),  # first shopping day of the ranker week
    ("warm", "a3", date(2020, 9, 3)),
    ("warm", "a3", date(2020, 9, 3)),  # same-day copy -> one target
    ("warm", "a4", date(2020, 9, 5)),  # later day of the same week -> not a target
    ("few", "a1", date(2020, 7, 1)),
    ("few", "a2", date(2020, 8, 1)),   # exactly 2 earlier days -> still few-shot
    ("few", "a5", date(2020, 9, 2)),   # on the cutoff -> a target, not history
    ("rich", "a1", date(2020, 1, 5)),  # history uses all data, not only the training window
    ("rich", "a2", date(2020, 6, 1)),
    ("rich", "a3", date(2020, 6, 1)),  # same day -> still one shopping day
    ("rich", "a1", date(2020, 9, 1)),  # day before the cutoff -> history
    ("rich", "a6", date(2020, 9, 8)),  # last day of the ranker week
    ("new", "a1", date(2020, 9, 4)),   # first purchase ever
    ("gone", "a1", date(2020, 8, 1)),  # buys nothing in any period -> no query
]
LATER_PURCHASES = [
    ("rich", "a7", date(2020, 9, 9)),  # first day of the validation week
    ("new", "a2", date(2020, 9, 10)),
    ("warm", "a1", date(2020, 9, 16)),
    ("warm", "a2", date(2020, 9, 23)),  # after the last period -> ignored
]

def make_connection(purchases: list[tuple]) -> duckdb.DuckDBPyConnection:
    """Create an in-memory database with the ``transactions`` and ``sample`` tables."""
    con = duckdb.connect()
    frames = {
        "transactions": pd.DataFrame(purchases, columns=["customer_id", "article_id", "t_dat"]),
        "sample": pd.DataFrame({"customer_id": SAMPLE}),
    }
    for name, frame in frames.items():
        con.register("frame_view", frame)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM frame_view")
        con.unregister("frame_view")
    return con


def rows_of(queries: pd.DataFrame, period: str) -> dict:
    """Summarise one period as {customer: (cohort, target date, history days)}."""
    return {
        row.customer_id: (row.cohort, f"{row.target_date:%m-%d}", row.n_history_days)
        for row in queries[queries["period"] == period].itertuples()
    }


@pytest.fixture
def built() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Queries and targets of the whole tiny data set."""
    return build_queries(make_connection(UNTIL_RANKER_WEEK + LATER_PURCHASES), CONFIG)

def test_ranker_queries(built):
    queries, _ = built
    assert rows_of(queries, "ranker") == {
        "warm": ("warm", "09-03", 1),
        "few": ("unseen_few_shot", "09-02", 2),
        "rich": ("unseen_rich_history", "09-08", 3),
        "new": ("new_no_history", "09-04", 0),
    }


def test_targets_are_the_distinct_articles_of_the_first_day(built):
    _, targets = built
    by_query = targets.groupby("query_id")["article_id"].apply(list).to_dict()
    assert by_query["ranker_warm"] == ["a2", "a3"]
    assert by_query["ranker_few"] == ["a5"]


def test_a_later_cutoff_counts_the_earlier_week_as_history(built):
    queries, _ = built
    assert rows_of(queries, "validation") == {
        "rich": ("unseen_rich_history", "09-09", 4),
        "new": ("unseen_few_shot", "09-10", 1),
    }
    assert rows_of(queries, "test") == {"warm": ("warm", "09-16", 3)}


def test_later_purchases_do_not_change_an_earlier_period(built):
    queries, targets = built
    early_queries, early_targets = build_queries(make_connection(UNTIL_RANKER_WEEK), CONFIG)
    ranker = lambda table: table[table["query_id"].str.startswith("ranker_")].reset_index(drop=True)
    # Compare values only: the empty later periods of the short data set change the column dtypes.
    pd.testing.assert_frame_equal(ranker(queries), ranker(early_queries), check_dtype=False)
    pd.testing.assert_frame_equal(ranker(targets), ranker(early_targets), check_dtype=False)


def test_validation_accepts_correct_queries_and_rejects_wrong_ones(built):
    queries, targets = built
    con = make_connection(UNTIL_RANKER_WEEK + LATER_PURCHASES)
    validate_queries(con, queries, targets, CONFIG)

    # A target taken from a later day of the same week.
    extra = pd.DataFrame({"query_id": ["ranker_warm"], "article_id": ["a4"]})
    with pytest.raises(ValueError, match="not purchases made on the target date"):
        validate_queries(con, queries, pd.concat([targets, extra], ignore_index=True), CONFIG)

    # A customer with history labelled as new.
    wrong = queries.copy()
    wrong.loc[wrong["query_id"] == "ranker_few", "cohort"] = "new_no_history"
    with pytest.raises(ValueError, match="earlier purchases"):
        validate_queries(con, wrong, targets, CONFIG)