"""Article features for the ranker: how popular, how new, how expensive and what kind.

Everything is computed from purchases strictly before the cutoff, over ALL customers,
for the articles that are on sale at that date (the only ones that can be candidates).

Input:  a DuckDB connection with the views ``transactions`` and ``articles``.
Output: the table ``article_ranking_features`` with one row per article on sale.
"""

from datetime import date, timedelta

import duckdb

ARTICLE_TABLE = "article_ranking_features"

# Numeric codes of the catalog, kept as integers for the tree model.
CATEGORY_COLUMNS = (
    "product_type_no",
    "graphical_appearance_no",
    "colour_group_code",
    "department_no",
    "index_group_no",
    "garment_group_no",
)


def build_article_features(con: duckdb.DuckDBPyConnection, cutoff: date, lookback_weeks: int) -> None:
    """Create the table ``article_ranking_features`` for one cutoff.

    Columns: ``sales_1w`` and ``sales_4w`` (purchases in the last 1 and
    ``lookback_weeks`` weeks), ``buyers_4w`` (distinct customers), ``trend``
    (last week compared with the weekly average; 1 = steady, above 1 = rising),
    ``days_since_first_sale`` (age of the article), ``days_since_last_sale``,
    ``avg_price_4w`` and the category codes.

    Args:
        con: Connection with the views ``transactions`` and ``articles``.
        cutoff: First day that must NOT be used.
        lookback_weeks: An article is on sale if it sold in this many weeks before the cutoff.
    """
    since = cutoff - timedelta(weeks=lookback_weeks)
    last_week = cutoff - timedelta(weeks=1)
    categories = ", ".join(f"TRY_CAST(a.{name} AS INTEGER) AS {name}" for name in CATEGORY_COLUMNS)
    con.execute(f"""
        CREATE OR REPLACE TABLE {ARTICLE_TABLE} AS
        WITH recent AS (
            SELECT article_id,
                   COUNT(*) FILTER (WHERE t_dat >= DATE '{last_week}') AS sales_1w,
                   COUNT(*)                                            AS sales_4w,
                   COUNT(DISTINCT customer_id)                         AS buyers_4w,
                   DATE_DIFF('day', MAX(t_dat), DATE '{cutoff}')       AS days_since_last_sale,
                   AVG(price)                                          AS avg_price_4w
            FROM transactions
            WHERE t_dat >= DATE '{since}' AND t_dat < DATE '{cutoff}'
            GROUP BY article_id
        ),
        first_sale AS (
            SELECT article_id, MIN(t_dat) AS first_day
            FROM transactions
            WHERE t_dat < DATE '{cutoff}'
            GROUP BY article_id
        )
        SELECT r.article_id,
               r.sales_1w,
               r.sales_4w,
               r.buyers_4w,
               r.sales_1w * {float(lookback_weeks)} / r.sales_4w   AS trend,
               DATE_DIFF('day', f.first_day, DATE '{cutoff}')      AS days_since_first_sale,
               r.days_since_last_sale,
               r.avg_price_4w,
               {categories}
        FROM recent r
        JOIN first_sale f ON r.article_id = f.article_id
        LEFT JOIN articles a ON r.article_id = a.article_id
    """)