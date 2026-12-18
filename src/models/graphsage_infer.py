"""Use a trained GraphSAGE to recommend articles for any customer at any cutoff date.

The model is frozen. Article embeddings are computed once from the graph of the
training-sample customers (their recent purchases before the cutoff). Any customer,
in the sample or not, is then embedded from their own profile and recent purchases:
this is the "inductive" property of GraphSAGE. Because article embeddings do not
depend on who is asking, they can later be stored in a FAISS index.

A customer without recent purchases is embedded from the profile alone.
"""

from datetime import date

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.models.graphsage import GraphSAGE


def build_customer_edges(
    con: duckdb.DuckDBPyConnection, customer_ids: list[str], start: date, cutoff: date
) -> np.ndarray:
    """Collect the purchases of the given customers between two dates as edges.

    Args:
        con: Connection with the views ``transactions`` and ``article_index``.
        customer_ids: Customers to embed; their position in this list is their node number.
        start: First day to use.
        cutoff: First day that must NOT be used.

    Returns:
        Array of shape (2, n_edges): row 0 = position in ``customer_ids``, row 1 = article_idx.
        One edge per (customer, article) pair.
    """
    con.register("query_customers", pd.DataFrame({"customer_id": customer_ids, "row": range(len(customer_ids))}))
    try:
        frame = con.execute(f"""
            SELECT DISTINCT q.row, a.article_idx
            FROM transactions t
            JOIN query_customers q ON t.customer_id = q.customer_id
            JOIN article_index a ON t.article_id = a.article_id
            WHERE t.t_dat >= DATE '{start}' AND t.t_dat < DATE '{cutoff}'
            ORDER BY q.row, a.article_idx
        """).df()
    finally:
        con.unregister("query_customers")
    return frame.to_numpy(dtype=np.int64).T


@torch.no_grad()
def article_states(
    model: GraphSAGE, customer_x: torch.Tensor, article_x: torch.Tensor, graph_edges: torch.Tensor
) -> list[torch.Tensor]:
    """Article vectors at every depth of the network, computed on the training-sample graph.

    Same computation as :meth:`GraphSAGE.forward` in evaluation mode, but the article
    vectors of every layer are kept, because embedding a customer needs them.

    Args:
        model: Trained model (put into evaluation mode here).
        customer_x: Features of the graph's customers.
        article_x: Features of all articles.
        graph_edges: Edges of the graph, rows (customer, article).

    Returns:
        ``n_layers + 1`` tensors: the article input of each layer, then the final embeddings.
    """
    model.eval()
    customers = F.relu(model.customer_input(customer_x))
    articles = F.relu(model.article_input(article_x))
    states = [articles]
    for layer in range(model.n_layers):
        new_customers = model.update_customers[layer]((articles, customers), graph_edges.flip(0))
        new_articles = model.update_articles[layer]((customers, articles), graph_edges)
        if layer < model.n_layers - 1:
            new_customers, new_articles = F.relu(new_customers), F.relu(new_articles)
        customers, articles = new_customers, new_articles
        states.append(articles)
    return states


@torch.no_grad()
def embed_customers(
    model: GraphSAGE, customer_x: torch.Tensor, states: list[torch.Tensor], customer_edges: torch.Tensor
) -> torch.Tensor:
    """Embed customers from their profile and purchases, without changing the articles.

    Args:
        model: Trained model.
        customer_x: Features of the customers to embed.
        states: Output of :func:`article_states`.
        customer_edges: Their edges, rows (position in ``customer_x``, article_idx).

    Returns:
        One embedding per customer.
    """
    model.eval()
    article_to_customer = customer_edges.flip(0)
    customers = F.relu(model.customer_input(customer_x))
    for layer in range(model.n_layers):
        customers = model.update_customers[layer]((states[layer], customers), article_to_customer)
        if layer < model.n_layers - 1:
            customers = F.relu(customers)
    return customers


@torch.no_grad()
def recommend(
    customer_emb: torch.Tensor, article_emb: torch.Tensor, allowed: torch.Tensor, k: int = 20, batch_size: int = 1024
) -> list[list[int]]:
    """Rank the allowed articles for every customer by the dot product.

    Args:
        customer_emb: One embedding per customer.
        article_emb: One embedding per article.
        allowed: Boolean tensor, True for articles that may be recommended.
        k: Length of each list.
        batch_size: Customers scored at once.

    Returns:
        For each customer the K best article indices, best first.
    """
    result: list[list[int]] = []
    for start in range(0, len(customer_emb), batch_size):
        scores = customer_emb[start:start + batch_size] @ article_emb.T
        scores[:, ~allowed] = -torch.inf
        result.extend(scores.topk(k, dim=1).indices.cpu().tolist())
    return result