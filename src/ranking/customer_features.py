"""Customer features and customer-article history for the ranker.

Everything is computed from purchases strictly before the cutoff. Two kinds of
information are prepared, each in its own table:

    customer_ranking_features  who the customer is (one row per customer)
    customer_article_history   articles this customer bought before
    customer_product_history   products (any colour of a model) bought before
    customer_type_share        share of the customer's purchases per product type
    customer_index_share       share per index group (ladies, men, children, ...)

The history tables are later joined to the candidates, giving the customer x article
features that rank fusion cannot see.

Input:  a DuckDB connection with the views ``transactions``, ``customers`` and ``articles``.
"""

from datetime import date

import duckdb
import pandas as pd

from src.data.features import build_customer_features

LOOKBACK_DAYS = 184  # window of the behaviour features, decided in Phase 2


def build_customer_tables(con: duckdb.DuckDBPyConnection, customer_ids: list[str], cutoff: date) -> None:
    """Create the five customer tables for one cutoff.

    Args:
        con: Connection with the views ``transactions``, ``customers`` and ``articles``.
        customer_ids: Customers to describe, each listed once.
        cutoff: First day that must NOT be used.
    """
    con.register("feature_customers", pd.DataFrame({"customer_id": customer_ids}))
    try:
        profile = build_customer_features(con, cutoff, LOOKBACK_DAYS)
        con.register("profile_view", profile)
        con.execute("CREATE OR REPLACE TABLE customer_ranking_features AS SELECT * FROM profile_view")
        con.unregister("profile_view")

        # All purchases of these customers before the cutoff, with what the article is.
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE past AS
            SELECT t.customer_id, t.article_id, t.t_dat, a.product_code,
                   TRY_CAST(a.product_type_no AS INTEGER) AS product_type_no,
                   TRY_CAST(a.index_group_no AS INTEGER)  AS index_group_no
            FROM transactions t
            SEMI JOIN feature_customers f ON t.customer_id = f.customer_id
            LEFT JOIN articles a ON t.article_id = a.article_id
            WHERE t.t_dat < DATE '{cutoff}'
        """)
        con.execute(f"""
            CREATE OR REPLACE TABLE customer_article_history AS
            SELECT customer_id, article_id,
                   COUNT(DISTINCT t_dat)                         AS times_bought,
                   DATE_DIFF('day', MAX(t_dat), DATE '{cutoff}') AS days_since_bought
            FROM past
            GROUP BY customer_id, article_id
        """)
        con.execute("""
            CREATE OR REPLACE TABLE customer_product_history AS
            SELECT customer_id, product_code, COUNT(*) AS product_purchases
            FROM past
            GROUP BY customer_id, product_code
        """)
        for table, column, share in [
            ("customer_type_share", "product_type_no", "type_share"),
            ("customer_index_share", "index_group_no", "index_share"),
        ]:
            con.execute(f"""
                CREATE OR REPLACE TABLE {table} AS
                SELECT customer_id, {column},
                       COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY customer_id) AS {share}
                FROM past
                GROUP BY customer_id, {column}
            """)
        con.execute("DROP TABLE past")
    finally:
        con.unregister("feature_customers")