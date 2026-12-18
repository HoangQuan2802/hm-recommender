"""Tests for GraphSAGE: the early-stopping split and the model itself.

The split is checked with purchases placed on the holdout boundaries; the model
is checked on a five-node graph where one article has no edge (a cold article).
"""

from datetime import date

import duckdb
import pandas as pd
import pytest
import torch

from src.data.graph import build_edges
from src.data.settings import load_data_config
from src.models.graphsage import GraphSAGE
from src.models.graphsage_data import holdout_split

# configs/data.yaml: holdout 08-26..09-01, training cutoff 09-02.
CONFIG = load_data_config()

# (customer_id, article_id, purchase date)
PURCHASES = [
    ("c1", "a1", date(2020, 8, 1)),
    ("c1", "a2", date(2020, 8, 25)),  # day before the holdout -> training edge
    ("c1", "a3", date(2020, 8, 26)),  # first day of the holdout -> answer, not an edge
    ("c1", "a3", date(2020, 8, 26)),  # same-day copy -> one answer
    ("c1", "a4", date(2020, 8, 26)),
    ("c1", "a1", date(2020, 8, 28)),  # later day of the holdout -> not an answer
    ("c2", "a1", date(2020, 8, 27)),  # first ever purchase inside the holdout -> no answers
    ("c3", "a2", date(2020, 7, 1)),   # buys nothing in the holdout
    ("c3", "a4", date(2020, 9, 2)),   # on the training cutoff -> must never appear
]


@pytest.fixture
def con() -> duckdb.DuckDBPyConnection:
    """Database with the purchases and the two index tables."""
    connection = duckdb.connect()
    frames = {
        "transactions": pd.DataFrame(PURCHASES, columns=["customer_id", "article_id", "t_dat"]),
        "customer_index": pd.DataFrame({"customer_id": ["c1", "c2", "c3"], "customer_idx": [0, 1, 2]}),
        "article_index": pd.DataFrame({"article_id": ["a1", "a2", "a3", "a4"], "article_idx": [0, 1, 2, 3]}),
    }
    for name, frame in frames.items():
        connection.register("frame_view", frame)
        connection.execute(f"CREATE TABLE {name} AS SELECT * FROM frame_view")
        connection.unregister("frame_view")
    return connection


def pairs(table: pd.DataFrame) -> list[tuple[int, int]]:
    """(customer_idx, article_idx) pairs of a table, as plain tuples."""
    return [(int(c), int(a)) for c, a in zip(table["customer_idx"], table["article_idx"])]


def test_training_edges_stop_before_the_holdout(con):
    edges, _ = holdout_split(con, CONFIG)
    assert pairs(edges) == [(0, 0), (0, 1), (2, 1)]


def test_answers_are_the_first_holdout_day_of_customers_with_history(con):
    _, targets = holdout_split(con, CONFIG)
    # c1 only (c2 has no history): a3 and a4 from 08-26, not a1 from 08-28.
    assert pairs(targets) == [(0, 2), (0, 3)]


def test_a_graph_cannot_reach_past_the_training_cutoff(con):
    with pytest.raises(ValueError, match="cutoff"):
        build_edges(con, CONFIG, end=date(2020, 9, 3))

# Model graph: customer 0 bought articles 0 and 1, customer 1 bought article 2. Article 3 has no edge.
EDGES = torch.tensor([[0, 0, 1], [0, 1, 2]])


@pytest.fixture
def setup() -> tuple[GraphSAGE, torch.Tensor, torch.Tensor]:
    """A small model in evaluation mode with random node features."""
    torch.manual_seed(0)
    model = GraphSAGE(customer_dim=3, article_dim=5, dim=8).eval()
    return model, torch.randn(2, 3), torch.randn(4, 5)


def test_every_node_gets_a_finite_embedding(setup):
    model, customer_x, article_x = setup
    with torch.no_grad():
        customers, articles = model(customer_x, article_x, EDGES)
    assert customers.shape == (2, 8) and articles.shape == (4, 8)
    assert torch.isfinite(customers).all() and torch.isfinite(articles).all()


def test_an_article_without_edges_depends_only_on_its_own_features(setup):
    model, customer_x, article_x = setup
    with torch.no_grad():
        _, before = model(customer_x, article_x, EDGES)
        _, after = model(customer_x + 5.0, article_x, EDGES)  # every customer changes
    assert torch.allclose(before[3], after[3], atol=1e-6)      # cold article: unaffected
    assert not torch.allclose(before[0], after[0], atol=1e-6)  # bought article: affected


def test_messages_follow_the_edges_in_both_directions(setup):
    model, customer_x, article_x = setup
    changed_article = article_x.clone()
    changed_article[2] += 5.0  # only customer 1 bought article 2
    with torch.no_grad():
        customers, _ = model(customer_x, article_x, EDGES)
        customers_changed, _ = model(customer_x, changed_article, EDGES)
    assert torch.allclose(customers[0], customers_changed[0], atol=1e-6)
    assert not torch.allclose(customers[1], customers_changed[1], atol=1e-6)


def test_a_hidden_edge_carries_no_information(setup):
    model, customer_x, article_x = setup
    hidden = EDGES[:, 1:]  # without the edge (customer 0, article 0)
    changed_article = article_x.clone()
    changed_article[0] += 5.0
    with torch.no_grad():
        customers, _ = model(customer_x, article_x, hidden)
        customers_changed, _ = model(customer_x, changed_article, hidden)
    # With the edge hidden, customer 0 cannot "see" article 0 at all.
    assert torch.allclose(customers, customers_changed, atol=1e-6)