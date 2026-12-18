"""Early-stopping split for GraphSAGE: the training graph before the holdout week.

The saved graph (graph_edges.parquet) covers all of Period A, including the holdout
week. While choosing the number of epochs, the model must not see that week, so the
edges are rebuilt up to its first day and the holdout purchases become the answers.

Input:  a DuckDB connection with the views ``transactions``, ``customer_index``, ``article_index``.
Output: (edges before the holdout, holdout targets).
"""

from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd

from src.data.graph import build_edges
from src.data.settings import DataConfig


def holdout_split(con: duckdb.DuckDBPyConnection, config: DataConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split Period A into a training graph and next-purchase answers.

    Targets follow the same definition as the real queries: the distinct articles a
    customer bought on their first shopping day inside the holdout week. Only customers
    with at least one purchase before the week are kept. Unlike SASRec, every article
    counts (also rare ones), because GraphSAGE can recommend any article.

    Args:
        con: DuckDB connection with the three views.
        config: Validated data configuration.

    Returns:
        ``edges``: ``customer_idx``, ``article_idx``, ``n_days`` before the holdout.
        ``targets``: one row per (``customer_idx``, ``article_idx``) to predict.
    """
    holdout = config.periods["retrieval_holdout"]
    edges = build_edges(con, config, end=holdout.start)
    con.register("edges_before_holdout", edges)
    try:
        targets = con.execute(f"""
            WITH week AS (
                SELECT c.customer_idx, a.article_idx, t.t_dat
                FROM transactions t
                JOIN customer_index c ON t.customer_id = c.customer_id
                JOIN article_index a ON t.article_id = a.article_id
                WHERE {holdout.sql_filter("t.t_dat")}
            ),
            first_day AS (SELECT customer_idx, MIN(t_dat) AS t_dat FROM week GROUP BY customer_idx)
            SELECT DISTINCT w.customer_idx, w.article_idx
            FROM week w JOIN first_day f ON w.customer_idx = f.customer_idx  AND w.t_dat = f.t_dat
            WHERE w.customer_idx IN (SELECT customer_idx FROM edges_before_holdout)
            ORDER BY w.customer_idx, w.article_idx
        """).df()
    finally:
        con.unregister("edges_before_holdout")
    return edges, targets

def article_catalog(con: duckdb.DuckDBPyConnection, cutoff: date, lookback_weeks: int, n_articles: int) -> np.ndarray:
    """Mark the articles that were on sale shortly before the cutoff (over all customers).

    Args:
        con: Connection with the views ``transactions`` and ``article_index``.
        cutoff: First day that must NOT be used.
        lookback_weeks: An article counts as available if it sold in this many weeks before the cutoff.
        n_articles: Number of article indices.

    Returns:
        Boolean array of length ``n_articles``.
    """
    start = cutoff - timedelta(weeks=lookback_weeks)
    sold = con.execute(f"""
        SELECT DISTINCT a.article_idx
        FROM transactions t JOIN article_index a ON t.article_id = a.article_id
        WHERE t.t_dat >= DATE '{start}' AND t.t_dat < DATE '{cutoff}'
    """).df()["article_idx"].to_numpy()
    mask = np.zeros(n_articles, dtype=bool)
    mask[sold] = True
    return mask