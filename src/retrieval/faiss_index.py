"""Exact inner-product search over article vectors with FAISS.

Each retrieval model gets its own index, because their vectors live in different
spaces and their scores cannot be compared. An index holds only the articles that
may be recommended at one cutoff date and answers with ``article_id`` values, so the
lists of different models can be combined directly.

``IndexFlatIP`` compares the query with every vector: the result is exact, and it is
fast enough for about 30,000 articles.
"""

import faiss
import numpy as np


class ItemIndex:
    """FAISS index over the vectors of the recommendable articles."""

    def __init__(self, vectors: np.ndarray, article_ids: np.ndarray) -> None:
        """Build the index.

        Args:
            vectors: One row per article, shape (n_articles, dim).
            article_ids: The article ID of every row.

        Raises:
            ValueError: If the two inputs have different lengths or no rows.
        """
        if len(vectors) != len(article_ids) or len(vectors) == 0:
            raise ValueError("vectors and article_ids must be non-empty and have the same length")
        self.article_ids = np.asarray(article_ids)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        # FAISS needs a contiguous float32 array.
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def __len__(self) -> int:
        """Number of articles in the index."""
        return self.index.ntotal

    def search(self, queries: np.ndarray, k: int) -> tuple[list[list[str]], np.ndarray]:
        """Find the K articles with the largest inner product for every query.

        Args:
            queries: One customer vector per row, shape (n_queries, dim).
            k: Length of each list; shortened if the index holds fewer articles.

        Returns:
            Article IDs per query (best first) and their scores, shape (n_queries, k).
        """
        k = min(k, len(self))  # beyond this FAISS would return the placeholder -1
        scores, rows = self.index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
        return self.article_ids[rows].tolist(), scores