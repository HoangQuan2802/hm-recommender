"""Join candidates, features and labels into the table the ranker reads.

One row is one (query, candidate article) pair:

    source features   rank of the article in every retrieval source, number of sources
    article features  popularity, age, price and category of the article
    customer features behaviour and profile of the customer
    pair features     what connects this customer to this article
    label             1 if the customer bought the article (only when targets are given)

A missing value means "not applicable" (for example the article was not proposed by a
source, or never bought before) and is left empty: the tree model handles it.

Input:  a DuckDB connection with the table ``candidates``, the tables built by
        ``build_article_features`` and ``build_customer_tables``, and the view ``articles``.
Output: the table ``ranking_rows``.
"""

import duckdb
import pandas as pd

RANKING_TABLE = "ranking_rows"
SOURCES = ("sasrec", "graphsage", "repurchase", "popularity")

SOURCE_FEATURES = tuple(f"{name}_rank" for name in SOURCES) + ("n_sources",)
ARTICLE_FEATURES = (
    "sales_1w", "sales_4w", "buyers_4w", "trend", "days_since_first_sale", "days_since_last_sale", "avg_price_4w",
    "product_type_no", "graphical_appearance_no", "colour_group_code", "department_no", "index_group_no",
    "garment_group_no",
)
CUSTOMER_FEATURES = (
    "n_purchases", "n_shopping_days", "days_since_last", "avg_price", "has_history", "age", "age_missing",
    "receives_news",
)
PAIR_FEATURES = (
    "times_bought", "days_since_bought", "product_purchases", "type_share", "index_share", "price_ratio",
)
FEATURE_COLUMNS = SOURCE_FEATURES + ARTICLE_FEATURES + CUSTOMER_FEATURES + PAIR_FEATURES


def build_ranking_table(
    con: duckdb.DuckDBPyConnection, queries: pd.DataFrame, targets: pd.DataFrame | None = None
) -> None:
    """Create the table ``ranking_rows`` for the queries in the candidate table.

    Args:
        con: Connection holding the candidates and the feature tables of the SAME cutoff.
        queries: Table with ``query_id`` and ``customer_id``.
        targets: Table with ``query_id`` and ``article_id`` (what was bought). Without
            it (serving) there is no ``label`` column.
    """
    con.register("ranking_queries", queries[["query_id", "customer_id"]])
    label, label_join = "", ""
    if targets is not None:
        con.register("ranking_targets", targets[["query_id", "article_id"]].drop_duplicates())
        label = ", CAST(y.article_id IS NOT NULL AS INTEGER) AS label"
        label_join = "LEFT JOIN ranking_targets y ON c.query_id = y.query_id AND c.article_id = y.article_id"
    ranks = ", ".join(f"c.{name}_rank" for name in SOURCES)
    n_sources = " + ".join(f"CAST(c.{name}_rank IS NOT NULL AS INTEGER)" for name in SOURCES)
    article = ", ".join(f"a.{name}" for name in ARTICLE_FEATURES)
    customer = ", ".join(f"u.{name}" for name in CUSTOMER_FEATURES)
    try:
        con.execute(f"""
            CREATE OR REPLACE TABLE {RANKING_TABLE} AS
            SELECT c.query_id, c.article_id,
                   {ranks},
                   {n_sources} AS n_sources,
                   {article},
                   {customer},
                   COALESCE(h.times_bought, 0)      AS times_bought,
                   h.days_since_bought,
                   COALESCE(p.product_purchases, 0) AS product_purchases,
                   COALESCE(ts.type_share, 0)       AS type_share,
                   COALESCE(xs.index_share, 0)      AS index_share,
                   a.avg_price_4w / u.avg_price     AS price_ratio
                   {label}
            FROM candidates c
            JOIN ranking_queries q ON c.query_id = q.query_id
            JOIN article_ranking_features a ON c.article_id = a.article_id
            JOIN customer_ranking_features u ON q.customer_id = u.customer_id
            LEFT JOIN articles m ON c.article_id = m.article_id
            LEFT JOIN customer_article_history h
                   ON q.customer_id = h.customer_id AND c.article_id = h.article_id
            LEFT JOIN customer_product_history p
                   ON q.customer_id = p.customer_id AND m.product_code = p.product_code
            LEFT JOIN customer_type_share ts
                   ON q.customer_id = ts.customer_id AND a.product_type_no = ts.product_type_no
            LEFT JOIN customer_index_share xs
                   ON q.customer_id = xs.customer_id AND a.index_group_no = xs.index_group_no
            {label_join}
        """)
    finally:
        con.unregister("ranking_queries")
        if targets is not None:
            con.unregister("ranking_targets")