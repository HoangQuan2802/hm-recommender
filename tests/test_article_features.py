"""Tests for the article ranking features on a hand-made sales history."""

from datetime import date

import duckdb
import pandas as pd
import pytest

from src.ranking.article_features import CATEGORY_COLUMNS, build_article_features

CUTOFF = date(2020, 9, 2)  # 4 weeks back = 08-05, 1 week back = 08-26


@pytest.fixture
def features() -> pd.DataFrame:
    """Features of three articles; only ``a`` and ``b`` are on sale at the cutoff."""
    con = duckdb.connect()
    transactions = pd.DataFrame(
        [
            ("c1", "a", date(2020, 6, 1), 9.0),    # first sale; outside the 4 weeks
            ("c1", "a", date(2020, 8, 5), 1.0),    # first day of the 4 weeks
            ("c1", "a", date(2020, 8, 26), 2.0),   # first day of the last week
            ("c2", "a", date(2020, 9, 1), 3.0),
            ("c3", "a", date(2020, 9, 2), 100.0),  # on the cutoff: the future
            ("c1", "b", date(2020, 8, 10), 5.0),
            ("c1", "gone", date(2020, 8, 4), 7.0),  # one day before the 4 weeks
        ],
        columns=["customer_id", "article_id", "t_dat", "price"],
    )
    articles = pd.DataFrame({"article_id": ["a", "b", "gone"]})
    for i, name in enumerate(CATEGORY_COLUMNS):
        articles[name] = [str(10 + i), str(20 + i), str(30 + i)]  # stored as text, like the raw data
    for name, frame in {"transactions": transactions, "articles": articles}.items():
        con.register(name, frame)
    build_article_features(con, CUTOFF, lookback_weeks=4)
    return con.execute("SELECT * FROM article_ranking_features ORDER BY article_id").df().set_index("article_id")

def test_only_articles_sold_in_the_window_are_described(features):
    assert features.index.tolist() == ["a", "b"]


def test_sales_counts_use_their_windows_and_never_the_cutoff_day(features):
    a = features.loc["a"]
    assert (a["sales_1w"], a["sales_4w"], a["buyers_4w"]) == (2, 3, 2)
    assert a["avg_price_4w"] == pytest.approx(2.0)  # (1 + 2 + 3) / 3
    assert a["days_since_last_sale"] == 1


def test_age_counts_from_the_very_first_sale(features):
    assert features.loc["a", "days_since_first_sale"] == 93  # 06-01 to 09-02
    assert features.loc["b", "days_since_first_sale"] == 23


def test_trend_compares_the_last_week_with_the_weekly_average(features):
    assert features.loc["a", "trend"] == pytest.approx(2 * 4 / 3)
    assert features.loc["b", "trend"] == 0


def test_category_codes_become_integers(features):
    assert [features.loc["b", name] for name in CATEGORY_COLUMNS] == [20, 21, 22, 23, 24, 25]
    assert all(pd.api.types.is_integer_dtype(features[name]) for name in CATEGORY_COLUMNS)