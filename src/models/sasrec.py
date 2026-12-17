"""The SASRec model: predicts the next purchased item from a sequence of items.

Architecture (a small Transformer, the same idea as a language model over items):
    item numbers -> item embedding + position embedding
                 -> N blocks of (masked self-attention, feed-forward)
                 -> one vector per position that summarises "what the customer wants next"
    The vector is compared with every item embedding by dot product to score all items.

Input:  tensor of item numbers, shape (batch, length), left-padded with 0.
Output: tensor of vectors, shape (batch, length, dim).
"""

import torch
from torch import nn

from src.models.sasrec_data import MAX_LEN, PAD


class SASRec(nn.Module):
    """Self-attentive sequential recommender."""

    def __init__(
        self,
        n_items: int,
        max_len: int = MAX_LEN,
        dim: int = 64,
        n_blocks: int = 2,
        n_heads: int = 2,
        dropout: float = 0.2,
    ) -> None:
        """Create the layers.

        Args:
            n_items: Number of items (numbers 1..n_items; 0 is padding).
            max_len: Longest input sequence.
            dim: Size of every embedding vector.
            n_blocks: Number of Transformer blocks.
            n_heads: Number of attention heads per block (dim must be divisible by it).
            dropout: Probability of randomly zeroing values while training (prevents memorising).
        """
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.item_embedding = nn.Embedding(n_items + 1, dim, padding_idx=PAD)
        self.position_embedding = nn.Embedding(max_len, dim)
        self.dropout = nn.Dropout(dropout)
        block = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=4 * dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,  # tensors are (batch, length, dim)
            norm_first=True,   # normalise before each sub-layer: more stable training
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=n_blocks, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(dim)
        
        # Small initial item vectors. With PyTorch's default (standard deviation 1) the very
        # first scores are huge and training would start from a poor point.
        nn.init.normal_(self.item_embedding.weight, std=dim**-0.5)
        with torch.no_grad():
            self.item_embedding.weight[PAD].zero_()  # the padding vector must stay exactly 0

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Compute one vector per position.

        Args:
            inputs: Item numbers, shape (batch, length), left-padded with 0.

        Returns:
            Vectors of shape (batch, length, dim). The vector at position t uses only
            items at positions up to t.
        """
        length = inputs.shape[1]
        is_pad = inputs == PAD

        # Item identity plus position in the window; padded positions are set to zero.
        positions = torch.arange(length, device=inputs.device)
        x = self.item_embedding(inputs) * self.dim**0.5 + self.position_embedding(positions)
        x = self.dropout(x) * (~is_pad).unsqueeze(-1)

        # True = "may not look at". Block the future and padded items, but let every
        # position see itself so that fully padded positions do not produce NaN.
        future = torch.triu(torch.ones(length, length, dtype=torch.bool, device=inputs.device), diagonal=1)
        blocked = future.unsqueeze(0) | is_pad.unsqueeze(1)
        blocked &= ~torch.eye(length, dtype=torch.bool, device=inputs.device)
        mask = blocked.repeat_interleave(self.n_heads, dim=0)  # one copy per attention head

        return self.final_norm(self.encoder(x, mask=mask))

    def score_items(self, hidden: torch.Tensor) -> torch.Tensor:
        """Score items by the dot product with the item embeddings.

        Args:
            hidden: Vectors from :meth:`forward`, shape (..., dim).

        Returns:
            Scores of shape (..., n_items + 1); column 0 (padding) should be ignored.
        """
        return hidden @ self.item_embedding.weight.T