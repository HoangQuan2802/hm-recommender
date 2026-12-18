"""Tests for GraphSAGE inference: which purchases become edges, that embedding a customer
on their own gives the model's own result, and how articles are ranked."""

from datetime import date

import duckdb
import pandas as pd
import pytest
import torch

from src.models.graphsage import GraphSAGE
from src.models.graphsage_infer import article_states, build_customer_edges, embed_customers, recommend

START, CUTOFF = date(2020, 7, 15), date(2020, 9, 9)


@pytest.fixture
def con() -> duckdb.DuckDBPyConnection:
    """Three customers with purchases inside, outside and on the edges of the window."""
    connection = duckdb.connect()
    frames = {
        "transactions": pd.DataFrame(
            [
                ("c1", "a1", date(2020, 7, 14)),  # one day too early
                ("c1", "a2", date(2020, 7, 15)),  # first day of the window
                ("c1", "a2", date(2020, 8, 1)),   # bought again: still one edge
                ("c2", "a3", date(2020, 9, 8)),   # last day before the cutoff
                ("c2", "a4", date(2020, 9, 9)),   # on the cutoff: the future
                ("c9", "a1", date(2020, 8, 1)),   # not asked for
            ],
            columns=["customer_id", "article_id", "t_dat"],
        ),
        "article_index": pd.DataFrame({"article_id": ["a1", "a2", "a3", "a4"], "article_idx": [0, 1, 2, 3]}),
    }
    for name, frame in frames.items():
        connection.register("frame_view", frame)
        connection.execute(f"CREATE TABLE {name} AS SELECT * FROM frame_view")
        connection.unregister("frame_view")
    return connection

def test_edges_use_only_the_window_and_number_customers_by_position(con):
    edges = build_customer_edges(con, ["c2", "nobody", "c1"], START, CUTOFF)
    # c2 is node 0, "nobody" (node 1) has no edge, c1 is node 2.
    assert edges.tolist() == [[0, 2], [2, 1]]


def test_no_purchases_gives_an_empty_edge_array(con):
    assert build_customer_edges(con, ["nobody"], START, CUTOFF).shape == (2, 0)

# 3 customers, 4 articles. Customer 2 has no edge; article 3 has no edge.
EDGES = torch.tensor([[0, 0, 1], [0, 1, 2]])


@pytest.fixture
def setup() -> tuple[GraphSAGE, torch.Tensor, torch.Tensor]:
    """An untrained model with random features (the two paths must agree for any weights)."""
    torch.manual_seed(0)
    model = GraphSAGE(customer_dim=3, article_dim=5, dim=8)
    return model, torch.randn(3, 3), torch.randn(4, 5)


def test_inductive_path_equals_the_full_forward_pass(setup):
    model, customer_x, article_x = setup
    states = article_states(model, customer_x, article_x, EDGES)
    with torch.no_grad():
        full_customers, full_articles = model.eval()(customer_x, article_x, EDGES)
    assert len(states) == model.n_layers + 1
    torch.testing.assert_close(states[-1], full_articles)
    torch.testing.assert_close(embed_customers(model, customer_x, states, EDGES), full_customers)


def test_one_customer_alone_gets_the_same_embedding(setup):
    model, customer_x, article_x = setup
    states = article_states(model, customer_x, article_x, EDGES)
    together = embed_customers(model, customer_x, states, EDGES)
    # Customer 0 asked on their own: same profile, same two purchases.
    alone = embed_customers(model, customer_x[:1], states, torch.tensor([[0, 0], [0, 1]]))
    torch.testing.assert_close(alone[0], together[0])

def test_recommend_ranks_allowed_articles_only():
    customers = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    articles = torch.tensor([[3.0, 0.0], [2.0, 5.0], [1.0, 1.0], [9.0, 9.0]])
    allowed = torch.tensor([True, True, True, False])  # article 3 is not on sale
    expected = [[0, 1], [1, 2], [1, 0]]
    assert recommend(customers, articles, allowed, k=2) == expected
    assert recommend(customers, articles, allowed, k=2, batch_size=2) == expected  # batching changes nothing