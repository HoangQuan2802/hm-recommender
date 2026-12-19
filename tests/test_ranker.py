"""Tests for the ranker on synthetic queries where one feature reveals the bought article."""

import numpy as np
import pandas as pd
import pytest

from src.ranking.dataset import FEATURE_COLUMNS
from src.ranking.ranker import rank_with_model, to_matrix, train_ranker

SMALL = {"n_estimators": 20, "early_stopping_rounds": 5}  # enough for this data, and fast


def synthetic(n_queries: int = 60, n_candidates: int = 8, without_positive: int = 10) -> pd.DataFrame:
    """In every query the bought article has the largest ``sales_1w``.

    The last ``without_positive`` queries have no bought article at all.
    """
    rng = np.random.default_rng(0)
    rows = []
    for q in range(n_queries):
        sales = rng.permutation(n_candidates)
        for a in range(n_candidates):
            row = {name: np.nan for name in FEATURE_COLUMNS}
            row.update(query_id=f"q{q:02d}", article_id=f"a{a}", sales_1w=sales[a],
                       label=int(sales[a] == n_candidates - 1 and q < n_queries - without_positive))
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def trained():
    """A model fitted once on the synthetic queries."""
    frame = synthetic()
    model, summary = train_ranker(frame, **SMALL)
    return frame, model, summary

def test_matrix_uses_the_fixed_column_order_and_keeps_gaps():
    frame = pd.DataFrame([{**{name: i for i, name in enumerate(FEATURE_COLUMNS)}, "label": 1}])
    frame["age"] = pd.array([pd.NA], dtype="Int32")
    matrix = to_matrix(frame[frame.columns[::-1]])  # columns given in another order
    expected = np.arange(len(FEATURE_COLUMNS), dtype=np.float32)
    expected[FEATURE_COLUMNS.index("age")] = np.nan
    np.testing.assert_array_equal(matrix[0], expected)


def test_queries_without_a_bought_article_are_not_used(trained):
    _, _, summary = trained
    assert summary["train_queries"] + summary["validation_queries"] == 50  # 10 of 60 have no positive
    assert summary["validation_queries"] == 10
    assert summary["train_rows"] == 40 * 8


def test_the_model_puts_the_bought_article_first(trained):
    frame, model, _ = trained
    ranked = rank_with_model(model, frame, k=3)
    bought = frame[frame["label"] == 1].set_index("query_id")["article_id"]
    assert all(ranked[query][0] == article for query, article in bought.items())
    assert len(ranked) == 60 and {len(items) for items in ranked.values()} == {3}


def test_equal_scores_are_ordered_by_article_id():
    class Flat:
        """Stand-in model that scores everything alike."""

        def predict(self, matrix):
            return np.zeros(len(matrix))

    frame = synthetic(n_queries=2, n_candidates=4, without_positive=0).iloc[::-1]
    assert rank_with_model(Flat(), frame, k=4) == {"q00": ["a0", "a1", "a2", "a3"], "q01": ["a0", "a1", "a2", "a3"]}


def test_training_needs_queries_with_a_positive():
    with pytest.raises(ValueError):
        train_ranker(synthetic(n_queries=5, without_positive=4), **SMALL)