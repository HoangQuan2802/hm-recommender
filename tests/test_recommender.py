"""Tests for serving one customer at a time, on a tiny shop with hand-written sources.

The feature tables and the union run for real; only the candidate sources and the
ranking model are replaced, so no trained model is needed.
"""

import os
from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.ranking.article_features import CATEGORY_COLUMNS, build_article_features
from src.ranking.dataset import FEATURE_COLUMNS
from src.serving.recommender import SORTED_FILE, Recommender, sort_by_customer

CUTOFF = date(2020, 9, 23)


class MostPopularFirst:
    """Stands in for XGBRanker: the better the popularity rank, the higher the score."""

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        rank = matrix[:, list(FEATURE_COLUMNS).index("popularity_rank")]
        return np.where(np.isnan(rank), 0.0, 100.0 - rank)


def fixed(lists: dict[str, list[str]]):
    """A source that always answers from a fixed table."""
    return lambda con, customer_ids: {c: lists[c] for c in customer_ids if c in lists}


@pytest.fixture
def service():
    """Three articles; customers with 0, 1, 2 and 3 shopping days, and one from the sample."""
    purchases = [
        ("warm", "2020-09-01", "A"),
        ("few", "2020-09-02", "A"),
        ("two", "2020-09-02", "A"), ("two", "2020-09-03", "A"),  # exactly the few-shot limit
        ("rich", "2020-09-03", "A"), ("rich", "2020-09-04", "B"), ("rich", "2020-09-05", "C"),
        ("later", "2020-09-23", "A"),  # on the cutoff day: must not count
    ]
    transactions = pd.DataFrame(purchases, columns=["customer_id", "t_dat", "article_id"])
    transactions["t_dat"] = pd.to_datetime(transactions["t_dat"]).dt.date
    transactions["price"] = 0.02
    articles = pd.DataFrame({"article_id": ["A", "B", "C"], "product_code": ["a", "b", "c"]})
    for column in CATEGORY_COLUMNS:
        articles[column] = "1"
    customers = pd.DataFrame({"customer_id": ["warm", "few", "rich"], "age": [30, 40, None],
                              "fashion_news_frequency": ["Regularly", "NONE", "NONE"]})
    customer_index = pd.DataFrame({"customer_id": ["warm"], "customer_idx": [0]})

    con = duckdb.connect()
    for name, table in [("transactions", transactions), ("articles", articles),
                        ("customers", customers), ("customer_index", customer_index)]:
        con.register(name, table)
    build_article_features(con, CUTOFF, 4)

    everyone = ["warm", "few", "rich", "later", "stranger"]
    sources = {
        "sasrec": fixed({"rich": ["C"]}),
        "graphsage": fixed({c: ["B"] for c in everyone}),
        "repurchase": fixed({"rich": ["B", "C"]}),
        "popularity": fixed({c: ["A", "B"] for c in everyone}),
    }
    yield Recommender(con, CUTOFF, sources, MostPopularFirst(), few_shot_max_days=2)
    con.close()


@pytest.mark.parametrize("customer_id, cohort", [
    ("warm", "warm"),
    ("few", "unseen_few_shot"),
    ("two", "unseen_few_shot"),
    ("rich", "unseen_rich_history"),
    ("stranger", "new_no_history"),
    ("later", "new_no_history"),
])
def test_cohort_uses_only_purchases_before_the_cutoff(service, customer_id, cohort):
    assert service.cohort(customer_id) == cohort


def test_items_are_ranked_and_name_their_sources(service):
    answer = service.recommend("rich", k=10)

    assert [(i.article_id, i.rank) for i in answer.items] == [("A", 1), ("B", 2), ("C", 3)]
    sources = {i.article_id: i.sources for i in answer.items}
    assert sources == {
        "A": ("popularity",),
        "B": ("graphsage", "repurchase", "popularity"),
        "C": ("sasrec", "repurchase"),
    }
    assert answer.cohort == "unseen_rich_history" and answer.cutoff == CUTOFF


def test_k_shortens_the_list(service):
    assert [i.article_id for i in service.recommend("rich", k=1).items] == ["A"]


def test_unknown_customer_gets_a_list_from_the_sources_that_can_answer(service):
    answer = service.recommend("stranger")

    assert [i.article_id for i in answer.items] == ["A", "B"]
    assert answer.cohort == "new_no_history"


def test_one_request_leaves_nothing_behind_for_the_next(service):
    first = service.recommend("stranger")
    service.recommend("rich")

    assert service.recommend("stranger") == first


@pytest.mark.parametrize("customer_id, k", [("", 10), ("rich", 0), ("rich", 101)])
def test_bad_requests_are_refused(service, customer_id, k):
    with pytest.raises(ValueError):
        service.recommend(customer_id, k)


def test_sorted_copy_holds_the_same_rows_and_follows_the_source(tmp_path):
    source = tmp_path / "transactions.parquet"
    frame = pd.DataFrame({"customer_id": ["b", "a", "b"], "t_dat": [3, 2, 1], "article_id": ["x", "y", "z"]})
    frame.to_parquet(source, index=False)

    target = sort_by_customer(tmp_path)

    assert target.name == SORTED_FILE
    assert pd.read_parquet(target)["article_id"].tolist() == ["y", "z", "x"]

    # Up to date: the copy is left alone.
    os.utime(source, (1_000, 1_000))
    os.utime(target, (2_000, 2_000))
    sort_by_customer(tmp_path)
    assert target.stat().st_mtime == 2_000

    # The source changed after the copy was written: it is rebuilt.
    frame.iloc[:2].to_parquet(source, index=False)
    os.utime(source, (3_000, 3_000))
    sort_by_customer(tmp_path)
    assert len(pd.read_parquet(target)) == 2