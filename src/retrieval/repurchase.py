"""Repurchase candidates: articles the customer has bought before and could buy again.

A customer often buys the same article again (another size, a second colour copy, a
replacement). The sequence and graph models are weak at this, and no model is needed:
the list comes straight from the transaction history with DuckDB.

Order: most recently bought first; among articles of the same day, the one bought on
more days first, then by article_id so the result is always the same.
"""

from datetime import date, timedelta

import duckdb
import pandas as pd


def repurchase_candidates(
    con: duckdb.DuckDBPyConnection,
    customer_ids: list[str],
    cutoff: date,
    catalog_lookback_weeks: int,
    k: int = 20,
) -> dict[str, list[str]]:
    """List each customer's own past articles that are still on sale.

    Args:
        con: Connection with the view ``transactions``.
        customer_ids: Customers to build a list for.
        cutoff: First day that must NOT be used.
        catalog_lookback_weeks: An article is on sale if anyone bought it in this many weeks before the cutoff.
        k: Largest length of a list.

    Returns:
        Customer ID to article IDs, best first. Customers with nothing to offer are absent.
    """
    on_sale_since = cutoff - timedelta(weeks=catalog_lookback_weeks)
    con.register("query_customers", pd.DataFrame({"customer_id": customer_ids}))
    try:
        frame = con.execute(f"""
            WITH on_sale AS (
                SELECT DISTINCT article_id
                FROM transactions
                WHERE t_dat >= DATE '{on_sale_since}' AND t_dat < DATE '{cutoff}'
            ),
            history AS (
                SELECT t.customer_id, t.article_id,
                       MAX(t.t_dat) AS last_day,
                       COUNT(DISTINCT t.t_dat) AS n_days
                FROM transactions t
                JOIN query_customers q ON t.customer_id = q.customer_id
                JOIN on_sale s ON t.article_id = s.article_id
                WHERE t.t_dat < DATE '{cutoff}'
                GROUP BY t.customer_id, t.article_id
            ),
            ranked AS (
                SELECT customer_id, article_id,
                       ROW_NUMBER() OVER (
                           PARTITION BY customer_id
                           ORDER BY last_day DESC, n_days DESC, article_id
                       ) AS position
                FROM history
            )
            SELECT customer_id, list(article_id ORDER BY position) AS articles
            FROM ranked
            WHERE position <= {int(k)}
            GROUP BY customer_id
        """).df()
    finally:
        con.unregister("query_customers")
    return {row.customer_id: list(row.articles) for row in frame.itertuples()}