"""Tests for the ranking metrics, the scorer and the popularity baseline.

Expected values are computed by hand in the comments, so a bug in the
implementation cannot hide behind a copy of the same formula.
"""

import math
from datetime import date

import duckdb
import pandas as pd
import pytest

from src.evaluation.evaluate import score_queries, summarize, targets_by_query
from src.evaluation.metrics import hit_rate_at_k, mrr_at_k, ndcg_at_k, recall_at_k
from src.models.popularity import compute_popularity, top_k


def test_recall_counts_hits_over_all_targets():
    # Top 3 = [x, a, y]: only "a" is a hit, and there are 2 targets -> 1/2.
    assert recall_at_k(["x", "a", "y", "b"], {"a", "b"}, k=3) == 0.5


def test_recall_denominator_is_full_target_set_even_when_k_is_smaller():
    # 3 targets, K = 2, both slots are hits -> 2/3 (not 2/2).
    assert recall_at_k(["a", "b"], {"a", "b", "c"}, k=2) == pytest.approx(2 / 3)


def test_ndcg_hand_computed_value():
    # Hit at position 2: DCG = 1/log2(3). Ideal for 2 targets, K=3: 1/log2(2) + 1/log2(3).
    dcg = 1 / math.log2(3)
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(["x", "a", "y", "b"], {"a", "b"}, k=3) == pytest.approx(dcg / ideal)


def test_ndcg_is_one_for_a_perfect_ranking_and_zero_for_no_hit():
    assert ndcg_at_k(["a", "b", "x"], {"a", "b"}, k=3) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], {"a"}, k=2) == 0.0


def test_ndcg_rewards_earlier_hits():
    assert ndcg_at_k(["a", "x"], {"a"}, k=2) > ndcg_at_k(["x", "a"], {"a"}, k=2)


def test_mrr_and_hit_rate():
    assert mrr_at_k(["x", "y", "a"], {"a"}, k=3) == pytest.approx(1 / 3)
    assert mrr_at_k(["x", "y", "a"], {"a"}, k=2) == 0.0  # the hit is beyond K
    assert hit_rate_at_k(["x", "a"], {"a"}, k=2) == 1.0
    assert hit_rate_at_k(["x", "a"], {"a"}, k=1) == 0.0


def test_short_and_empty_lists_are_allowed():
    assert recall_at_k([], {"a"}, k=10) == 0.0
    assert ndcg_at_k(["a"], {"a"}, k=10) == pytest.approx(1.0)


@pytest.mark.parametrize("metric", [recall_at_k, ndcg_at_k, mrr_at_k, hit_rate_at_k])
def test_invalid_inputs_are_rejected(metric):
    with pytest.raises(ValueError):
        metric(["a", "a"], {"a"}, k=2)  # duplicated recommendation
    with pytest.raises(ValueError):
        metric(["a"], set(), k=2)  # no targets
    with pytest.raises(ValueError):
        metric(["a"], {"a"}, k=0)  # non-positive K


def test_score_queries_keeps_queries_without_recommendations():
    targets = {"q1": {"a"}, "q2": {"b"}}
    scores = score_queries({"q1": ["a"], "q2": []}, targets, ks=(1,))
    assert len(scores) == 2
    assert scores.set_index("query_id").loc["q2", "recall@1"] == 0.0


def test_summarize_averages_by_group():
    scores = pd.DataFrame({"query_id": ["q1", "q2", "q3"], "recall@10": [1.0, 0.0, 0.5]})
    queries = pd.DataFrame({"query_id": ["q1", "q2", "q3"], "cohort": ["warm", "warm", "new"]})
    summary = summarize(scores, queries, by=["cohort"]).set_index("cohort")
    assert summary.loc["warm", "recall@10"] == 0.5
    assert summary.loc["warm", "n_queries"] == 2
    assert summary.loc["new", "recall@10"] == 0.5


def test_targets_by_query_groups_rows():
    frame = pd.DataFrame({"query_id": ["q1", "q1", "q2"], "article_id": ["a", "b", "c"]})
    assert targets_by_query(frame) == {"q1": {"a", "b"}, "q2": {"c"}}


def test_popularity_counts_only_the_weeks_before_the_cutoff():
    rows = [
        ("old", date(2020, 9, 1)),    # before the 1-week window -> ignored
        ("hot", date(2020, 9, 2)),    # first day of the window -> counted
        ("hot", date(2020, 9, 8)),    # last day before the cutoff -> counted
        ("tie_b", date(2020, 9, 5)),
        ("tie_a", date(2020, 9, 5)),
        ("future", date(2020, 9, 9)),  # on the cutoff -> must NOT be counted
    ]
    con = duckdb.connect()
    con.register("tx", pd.DataFrame(rows, columns=["article_id", "t_dat"]).assign(t_dat=lambda d: pd.to_datetime(d.t_dat).dt.date))
    con.execute("CREATE VIEW transactions AS SELECT * FROM tx")
    popularity = compute_popularity(con, cutoff=date(2020, 9, 9), lookback_weeks=1)
    # "hot" has 2 purchases; the two ties have 1 each and are ordered by article_id.
    assert popularity["article_id"].tolist() == ["hot", "tie_a", "tie_b"]
    assert top_k(popularity, 2) == ["hot", "tie_a"]
    assert top_k(popularity, 10) == ["hot", "tie_a", "tie_b"]  # fewer than K available