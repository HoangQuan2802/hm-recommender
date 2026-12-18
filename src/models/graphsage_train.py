"""Training utilities for GraphSAGE: what each training step hides from the model.

Two things are removed from the message graph at every step:
    1. the target edges (the purchases to predict), so the model cannot read the answer;
    2. ALL edges of a random share of customers and articles ("cold-start simulation").
       Their embeddings can then only come from their own features, so the model has
       to learn to use features, which is what new customers and articles will need.
The targets of a cold node stay in the loss: that is where the learning happens.
"""

import copy
import logging

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.metrics import recall_at_k
from src.models.graphsage import GraphSAGE

logger = logging.getLogger(__name__)


def split_edges(edge_index: torch.Tensor, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose a random batch of target edges; the remaining edges may carry messages.

    Args:
        edge_index: All training edges, shape (2, n_edges), rows (customer, article).
        batch_size: Number of target edges.

    Returns:
        Message edges and target edges (disjoint, together they are all edges).
    """
    order = torch.randperm(edge_index.shape[1], device=edge_index.device)
    return edge_index[:, order[batch_size:]], edge_index[:, order[:batch_size]]


def drop_cold_nodes(
    message_edges: torch.Tensor, n_customers: int, n_articles: int, customer_rate: float, article_rate: float
) -> torch.Tensor:
    """Remove every edge of randomly chosen customers and articles.

    Args:
        message_edges: Edges that may carry messages.
        n_customers: Number of customer nodes.
        n_articles: Number of article nodes.
        customer_rate: Share of customers to make cold (0 = none).
        article_rate: Share of articles to make cold (0 = none).

    Returns:
        The edges whose customer and article are both not cold.
    """
    device = message_edges.device
    cold_customer = torch.rand(n_customers, device=device) < customer_rate
    cold_article = torch.rand(n_articles, device=device) < article_rate
    keep = ~(cold_customer[message_edges[0]] | cold_article[message_edges[1]])
    return message_edges[:, keep]


def sampled_softmax_loss(
    model: GraphSAGE,
    customer_x: torch.Tensor,
    article_x: torch.Tensor,
    message_edges: torch.Tensor,
    target_edges: torch.Tensor,
    negative_pool: torch.Tensor,
    n_negatives: int = 2000,
) -> torch.Tensor:
    """Each hidden purchase must outrank many random articles at once.

    For every target the true article competes with ``n_negatives`` random ones
    (the same random set for the whole batch), and the loss is the cross-entropy
    of picking the true one. This is a harder exercise than comparing with a single
    random article (BPR).

    Args:
        model: The model being trained.
        customer_x: Customer features.
        article_x: Article features.
        message_edges: Edges the model may see.
        target_edges: Hidden purchases, shape (2, batch).
        negative_pool: Article indices to draw the random negatives from.
        n_negatives: Number of random articles each target competes with.

    Returns:
        A scalar loss; ``ln(n_negatives + 1)`` means the model is guessing.
    """
    customers, positives = target_edges
    choice = torch.randint(len(negative_pool), (n_negatives,), device=negative_pool.device)
    customer_emb, article_emb = model(customer_x, article_x, message_edges)
    users = customer_emb[customers]
    positive = (users * article_emb[positives]).sum(dim=1, keepdim=True)
    negative = users @ article_emb[negative_pool[choice]].T
    logits = torch.cat([positive, negative], dim=1)  # column 0 is the true article
    return F.cross_entropy(logits, torch.zeros(len(users), dtype=torch.long, device=users.device))


@torch.no_grad()
def evaluate_holdout(
    model: GraphSAGE,
    customer_x: torch.Tensor,
    article_x: torch.Tensor,
    graph_edges: torch.Tensor,
    holdout: dict[int, set[int]],
    seen: dict[int, set[int]],
    catalog: torch.Tensor,
    k: int = 10,
    batch_size: int = 1024,
) -> dict[str, float]:
    """Recall@K of the holdout purchases, ranking every article on sale.

    Scores are the plain dot products of the embeddings: no popularity or other
    signal is added, so the numbers show what GraphSAGE itself can do.

    Args:
        model: The model to score (switched to evaluation mode, then restored).
        customer_x: Customer features.
        article_x: Article features.
        graph_edges: Edges used to compute the embeddings (nothing from the holdout).
        holdout: Customer index to the set of article indices bought in the holdout.
        seen: Customer index to the articles bought before the holdout (whole history).
        catalog: Boolean tensor, True for articles that may be recommended.
        k: Length of the recommendation list.
        batch_size: Customers scored at once.

    Returns:
        ``recall`` over all targets and ``new_recall`` over targets the customer had
        not bought before (seen articles are then also removed from the list).
    """
    was_training = model.training
    model.eval()
    customer_emb, article_emb = model(customer_x, article_x, graph_edges)
    customers = sorted(holdout)
    recalls, new_recalls = [], []
    for start in range(0, len(customers), batch_size):
        chunk = customers[start:start + batch_size]
        scores = customer_emb[chunk] @ article_emb.T
        scores[:, ~catalog] = -torch.inf
        top = scores.topk(k, dim=1).indices.cpu().tolist()
        rows = [row for row, c in enumerate(chunk) for _ in seen.get(c, ())]
        columns = [a for c in chunk for a in seen.get(c, ())]
        scores[rows, columns] = -torch.inf  # second list: without anything already bought
        top_new = scores.topk(k, dim=1).indices.cpu().tolist()
        for i, customer in enumerate(chunk):
            relevant = holdout[customer]
            recalls.append(recall_at_k(top[i], relevant, k))
            new = relevant - seen.get(customer, set())
            if new:
                new_recalls.append(recall_at_k(top_new[i], new, k))
    model.train(was_training)
    return {"recall": float(np.mean(recalls)), "new_recall": float(np.mean(new_recalls))}


def train_graphsage(
    model: GraphSAGE,
    customer_x: torch.Tensor,
    article_x: torch.Tensor,
    graph_edges: torch.Tensor,
    holdout: dict[int, set[int]],
    seen: dict[int, set[int]],
    catalog: torch.Tensor,
    batch_size: int = 4096,
    learning_rate: float = 1e-2,
    cold_customer_rate: float = 0.1,
    cold_article_rate: float = 0.1,
    n_negatives: int = 2000,
    max_epochs: int = 100,
    patience: int = 10,
) -> tuple[list[dict], int]:
    """Train with early stopping on the holdout and keep the best epoch's weights.

    Args:
        model: Model on the same device as the tensors.
        customer_x: Customer features.
        article_x: Article features.
        graph_edges: Training edges, all before the holdout week.
        holdout: Holdout purchases per customer.
        seen: Articles each customer bought before the holdout.
        catalog: Articles that may be recommended.
        batch_size: Hidden target edges per step.
        learning_rate: Step size of the Adam optimizer.
        cold_customer_rate: Share of customers made cold at every step.
        cold_article_rate: Share of articles made cold at every step.
        n_negatives: Random articles each target competes with in the loss.
        max_epochs: Upper limit on the number of epochs (about every edge is a target once per epoch).
        patience: Epochs without improvement of ``new_recall`` before stopping.

    Returns:
        History per epoch and the best epoch; the model holds that epoch's weights.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    negative_pool = graph_edges[1].unique()
    steps = max(1, graph_edges.shape[1] // batch_size)
    history: list[dict] = []
    best_score, best_epoch, best_weights = -1.0, 0, None

    for epoch in range(1, max_epochs + 1):
        model.train()
        losses = []
        for _ in range(steps):
            message_edges, target_edges = split_edges(graph_edges, batch_size)
            message_edges = drop_cold_nodes(
                message_edges, len(customer_x), len(article_x), cold_customer_rate, cold_article_rate
            )
            loss = sampled_softmax_loss(
            model, customer_x, article_x, message_edges, target_edges, negative_pool, n_negatives
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        scores = evaluate_holdout(model, customer_x, article_x, graph_edges, holdout, seen, catalog)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **scores})
        logger.info(
            "epoch %3d  train loss %.3f  holdout recall@10 %.4f  new-item recall@10 %.4f",
            epoch, history[-1]["train_loss"], scores["recall"], scores["new_recall"],
        )

        if scores["new_recall"] > best_score:
            best_score, best_epoch = scores["new_recall"], epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            logger.info("Stop: no improvement for %d epochs (best epoch %d)", patience, best_epoch)
            break

    model.load_state_dict(best_weights)
    return history, best_epoch