"""Feature-aware GraphSAGE for the bipartite customer-article graph.

Every node starts from its own features: customers (3 numbers) and articles (564
one-hot columns) are first projected to the same size. Then each layer gives every
node a new vector that mixes its own vector with the MEAN of its neighbours' vectors:
    article  <- own vector + mean over the customers who bought it
    customer <- own vector + mean over the articles they bought
Customers and articles use separate weights, because they play different roles.

A node without neighbours (a new article, a new customer) still gets a vector: the
neighbour part is zero and the result depends on its own features alone. That is
what makes cold start possible.

Input:  customer features, article features, edge_index (row 0 = customer, row 1 = article).
Output: one embedding per customer and one per article, all of size ``dim``.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv


class GraphSAGE(nn.Module):
    """Two-sided GraphSAGE encoder."""

    def __init__(
        self,
        customer_dim: int,
        article_dim: int,
        dim: int = 64,
        n_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        """Create the layers.

        Args:
            customer_dim: Number of customer features.
            article_dim: Number of article features.
            dim: Size of every embedding vector.
            n_layers: Number of message-passing layers (information travels this many steps).
            dropout: Probability of randomly zeroing values while training.
        """
        super().__init__()
        self.n_layers = n_layers
        # Different feature sizes are first projected to the same size.
        self.customer_input = nn.Linear(customer_dim, dim)
        self.article_input = nn.Linear(article_dim, dim)
        # One SAGEConv per direction and layer: (source size, destination size) -> output size.
        self.update_customers = nn.ModuleList([SAGEConv((dim, dim), dim, aggr="mean") for _ in range(n_layers)])
        self.update_articles = nn.ModuleList([SAGEConv((dim, dim), dim, aggr="mean") for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, customer_x: torch.Tensor, article_x: torch.Tensor, edge_index: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the embedding of every node.

        Args:
            customer_x: Customer features, shape (n_customers, customer_dim).
            article_x: Article features, shape (n_articles, article_dim).
            edge_index: Edges as (customer_idx, article_idx), shape (2, n_edges).
                Only these edges carry messages.

        Returns:
            Customer embeddings (n_customers, dim) and article embeddings (n_articles, dim).
        """
        customer_to_article = edge_index          # source = customer, destination = article
        article_to_customer = edge_index.flip(0)  # the same edges seen from the other side

        customers = F.relu(self.customer_input(customer_x))
        articles = F.relu(self.article_input(article_x))
        for layer in range(self.n_layers):
            # Both sides are updated from the previous layer's vectors (not from each other's new ones).
            new_customers = self.update_customers[layer]((articles, customers), article_to_customer)
            new_articles = self.update_articles[layer]((customers, articles), customer_to_article)
            if layer < self.n_layers - 1:  # the last layer stays linear: its output is the embedding
                new_customers = self.dropout(F.relu(new_customers))
                new_articles = self.dropout(F.relu(new_articles))
            customers, articles = new_customers, new_articles
        return customers, articles