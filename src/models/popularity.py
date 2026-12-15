"""Non-personalized popularity baseline.

Every customer receives the same list: the articles bought most often in the
weeks before the cutoff. It uses no customer information, so it is NOT
personalization. It is the baseline every other model has to beat, and the
fallback for customers about whom nothing is known.

Only purchases strictly before the cutoff are counted, so the list never sees
the period it is evaluated on.
"""

from datetime import date, timedelta

import duckdb
import pandas as pd


def compute_popularity(con: duckdb.DuckDBPyConnection, cutoff: date, lookback_weeks: int) -> pd.DataFrame:
    """Count purchases per article in the weeks before the cutoff.

    Args:
        con: DuckDB connection with a ``transactions`` view.
        cutoff: First day that must NOT be counted.
        lookback_weeks: Number of whole weeks before the cutoff to count.

    Returns:
        Table ``article_id, n_purchases`` sorted from most to least purchased.
        Ties are broken by ``article_id`` so the order is deterministic.

    Raises:
        ValueError: If ``lookback_weeks`` is not positive.
    """
    if lookback_weeks <= 0:
        raise ValueError("lookback_weeks must be positive")
    start = cutoff - timedelta(weeks=lookback_weeks)
    return con.execute(f"""
        SELECT article_id, COUNT(*) AS n_purchases
        FROM transactions
        WHERE t_dat >= DATE '{start}' AND t_dat < DATE '{cutoff}'
        GROUP BY article_id
        ORDER BY n_purchases DESC, article_id
    """).df()


def top_k(popularity: pd.DataFrame, k: int) -> list[str]:
    """Take the K most popular articles.

    Args:
        popularity: Output of :func:`compute_popularity`.
        k: Number of articles to return.

    Returns:
        Article IDs, most popular first (fewer than K if the catalog is smaller).
    """
    return popularity["article_id"].head(k).tolist()