"""Tests for the GraphSAGE training utilities: the recent-purchase graph, the catalog,
what each step hides, the loss and the holdout score.

Scores and losses are checked with a stand-in model that returns embeddings chosen by
hand, so the expected numbers can be worked out without training anything.
"""

import math
from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src.data.graph import build_edges
from src.data.settings import load_data_config
from src.models.graphsage_data import article_catalog
from src.models.graphsage_train import drop_cold_nodes, evaluate_holdout, sampled_softmax_loss, split_edges

CONFIG = load_data_config()
CUTOFF = date(2020, 8, 26)


@pytest.fixture
def con() -> duckdb.DuckDBPyConnection:
    """One customer buying four articles around the edges of a 4-week window before 08-26."""
    connection = duckdb.connect()
    frames = {
        "transactions": pd.DataFrame(
            [
                ("c1", "a1", date(2020, 7, 28)),  # one day before the 4-week window
                ("c1", "a2", date(2020, 7, 29)),  # first day of the window
                ("c1", "a3", date(2020, 8, 25)),  # last day before the cutoff
                ("c1", "a4", date(2020, 8, 26)),  # on the cutoff
            ],
            columns=["customer_id", "article_id", "t_dat"],
        ),
        "customer_index": pd.DataFrame({"customer_id": ["c1"], "customer_idx": [0]}),
        "article_index": pd.DataFrame({"article_id": ["a1", "a2", "a3", "a4"], "article_idx": [0, 1, 2, 3]}),
    }
    for name, frame in frames.items():
        connection.register("frame_view", frame)
        connection.execute(f"CREATE TABLE {name} AS SELECT * FROM frame_view")
        connection.unregister("frame_view")
    return connection

def test_a_start_date_keeps_only_recent_purchases(con):
    assert build_edges(con, CONFIG, end=CUTOFF)["article_idx"].tolist() == [0, 1, 2]
    assert build_edges(con, CONFIG, end=CUTOFF, start=date(2020, 7, 29))["article_idx"].tolist() == [1, 2]


def test_catalog_holds_articles_sold_in_the_window_before_the_cutoff(con):
    mask = article_catalog(con, CUTOFF, lookback_weeks=4, n_articles=5)
    assert np.flatnonzero(mask).tolist() == [1, 2]  # not the day before the window, not the cutoff day

# Ten edges: 5 customers x 2 articles each.
EDGES = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3, 4, 4], [0, 1, 1, 2, 2, 3, 3, 4, 4, 0]])


def as_pairs(edges: torch.Tensor) -> set[tuple[int, int]]:
    """Edges as a set of (customer, article) tuples."""
    return set(map(tuple, edges.T.tolist()))


def test_targets_and_message_edges_are_disjoint_and_complete():
    torch.manual_seed(0)
    message, target = split_edges(EDGES, batch_size=3)
    assert target.shape[1] == 3 and message.shape[1] == 7
    assert not as_pairs(message) & as_pairs(target)               # no answer is visible
    assert as_pairs(message) | as_pairs(target) == as_pairs(EDGES)  # nothing is lost


def test_a_cold_node_loses_all_of_its_edges():
    torch.manual_seed(1)
    assert torch.equal(drop_cold_nodes(EDGES, 5, 5, 0.0, 0.0), EDGES)
    assert drop_cold_nodes(EDGES, 5, 5, 1.0, 0.0).shape[1] == 0  # every customer cold
    assert drop_cold_nodes(EDGES, 5, 5, 0.0, 1.0).shape[1] == 0  # every article cold
    kept = drop_cold_nodes(EDGES, 5, 5, 0.0, 0.5)
    assert 0 < kept.shape[1] < EDGES.shape[1]
    for article in range(5):  # all edges of an article stay, or all of them go
        assert int((kept[1] == article).sum()) in (0, int((EDGES[1] == article).sum()))

class FixedEmbeddings(nn.Module):
    """Stand-in model: ignores its inputs and returns the given embeddings."""

    def __init__(self, customers: list, articles: list) -> None:
        super().__init__()
        self.customers = torch.tensor(customers, dtype=torch.float32)
        self.articles = torch.tensor(articles, dtype=torch.float32)

    def forward(self, *_) -> tuple[torch.Tensor, torch.Tensor]:
        return self.customers, self.articles


def test_loss_is_small_when_the_true_article_wins_and_ln_n_when_guessing():
    target = torch.tensor([[0], [0]])  # customer 0 bought article 0
    negatives = torch.tensor([1, 2])
    good = FixedEmbeddings([[10, 0]], [[10, 0], [-10, 0], [-10, 0]])
    blind = FixedEmbeddings([[0, 0]], [[0, 0], [0, 0], [0, 0]])
    assert sampled_softmax_loss(good, None, None, None, target, negatives, n_negatives=4).item() < 1e-6
    loss = sampled_softmax_loss(blind, None, None, None, target, negatives, n_negatives=4)
    assert loss.item() == pytest.approx(math.log(5))  # 1 true + 4 negatives, all equal


def test_holdout_scores_match_a_hand_computed_example():
    # Both customers rank the articles 4 > 0 > 1 > 2 > 3; article 4 is not on sale.
    model = FixedEmbeddings([[1, 0], [1, 0]], [[5, 0], [4, 0], [3, 0], [2, 0], [9, 0]])
    catalog = torch.tensor([True, True, True, True, False])
    seen = {0: {0}, 1: {1}}
    holdout = {0: {0, 2}, 1: {1}}
    scores = evaluate_holdout(model, None, None, torch.empty(2, 0, dtype=torch.long), holdout, seen, catalog, k=2)
    # All targets: customer 0 finds 1 of 2 in [0, 1]; customer 1 finds 1 of 1.
    assert scores["recall"] == pytest.approx(0.75)
    # New targets only: customer 0 gets [1, 2] and finds article 2; customer 1 bought nothing new.
    assert scores["new_recall"] == pytest.approx(1.0)
    assert model.training  # the model is put back into its previous mode