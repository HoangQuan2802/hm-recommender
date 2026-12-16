"""Turn article metadata into numeric features.

Input:  articles.parquet, article_index.parquet.
Output: a sparse 0/1 matrix whose row i describes the article with article_idx i.

Rules (see notebooks/05_article_features.ipynb and PROJECT_STATUS.md):
    * 11 categorical columns, one-hot encoded.
    * The encoder learns its category lists from training articles only.
    * A value unseen during training becomes all zeros ("unknown"), not an error.
    * Free text (product name and description) is not used yet.
"""

import argparse
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
import duckdb
import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import csr_matrix, load_npz, save_npz
from sklearn.preprocessing import OneHotEncoder

from src.config import PROCESSED_DIR
from src.data.graph import EDGES_FILE, GRAPH_MANIFEST_FILE
from src.data.mappings import ARTICLE_INDEX_FILE

logger = logging.getLogger(__name__)

ARTICLE_MATRIX_FILE = "article_features.npz"
ARTICLE_ENCODER_FILE = "article_encoder.joblib"
ARTICLE_MANIFEST_FILE = "article_features_manifest.json"

ARTICLE_FEATURE_COLUMNS = (
    "product_type_name",
    "product_group_name",
    "graphical_appearance_name",
    "colour_group_name",
    "perceived_colour_value_name",
    "perceived_colour_master_name",
    "department_name",
    "index_name",
    "index_group_name",
    "section_name",
    "garment_group_name",
)

def order_articles(articles: pd.DataFrame, article_index: pd.DataFrame) -> pd.DataFrame:
    """Sort the article metadata so that row i is the article with ``article_idx`` i.

    Args:
        articles: Article metadata with an ``article_id`` column.
        article_index: Mapping table with ``article_idx`` and ``article_id``.

    Returns:
        Metadata in index order.

    Raises:
        ValueError: If an indexed article has no metadata row.
    """
    ordered = (
        article_index[["article_idx", "article_id"]]
        .merge(articles, on="article_id", how="left", validate="one_to_one", indicator=True)
        .sort_values("article_idx", ignore_index=True)
    )
    n_missing = int((ordered["_merge"] != "both").sum())
    if n_missing:
        raise ValueError(f"{n_missing} indexed articles have no metadata")
    return ordered.drop(columns="_merge")

def fit_article_encoder(train_articles: pd.DataFrame) -> OneHotEncoder:
    """Learn the category lists from the training articles.

    Args:
        train_articles: Metadata of the articles that appear in the training graph only.

    Returns:
        The fitted encoder.
    """
    encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    encoder.fit(train_articles[list(ARTICLE_FEATURE_COLUMNS)])
    return encoder

def encode_articles(encoder: OneHotEncoder, articles: pd.DataFrame) -> csr_matrix:
    """Encode articles with an already fitted encoder.

    The same function is used offline for the whole catalog and later online for
    a new product, so both always get identical features.

    Args:
        encoder: Output of :func:`fit_article_encoder`.
        articles: Metadata to encode, in the row order wanted in the result.

    Returns:
        Sparse matrix of shape (number of articles, number of categories).
    """
    return encoder.transform(articles[list(ARTICLE_FEATURE_COLUMNS)]).tocsr()

def build_customer_features(con: duckdb.DuckDBPyConnection, cutoff: date, lookback_days: int) -> pd.DataFrame:
    """Describe customers using only information available before the cutoff.

    Behaviour features come from purchases in the window before the cutoff. Profile
    features (age, newsletter) have no timestamp in the source data; we assume they
    were stable, which is a documented limitation.

    Args:
        con: DuckDB connection with the views ``transactions``, ``customers`` and
            ``feature_customers`` (one ``customer_id`` column: who to describe).
        cutoff: First day that must NOT be used.
        lookback_days: Length of the history window in days.

    Returns:
        One row per requested customer, sorted by ``customer_id``. Customers without
        purchases in the window get zero counts, ``has_history`` = 0 and missing
        values for recency and price.
    """
    return con.execute(f"""
        WITH history AS (
            SELECT
                t.customer_id,
                COUNT(*)                                        AS n_purchases,
                COUNT(DISTINCT t.t_dat)                         AS n_shopping_days,
                DATE_DIFF('day', MAX(t.t_dat), DATE '{cutoff}') AS days_since_last,
                AVG(t.price)                                    AS avg_price
            FROM transactions t
            SEMI JOIN feature_customers f ON t.customer_id = f.customer_id
            WHERE t.t_dat >= DATE '{cutoff}' - INTERVAL {int(lookback_days)} DAY
              AND t.t_dat <  DATE '{cutoff}'
            GROUP BY t.customer_id
        )
        SELECT
            f.customer_id,
            COALESCE(h.n_purchases, 0)                  AS n_purchases,
            COALESCE(h.n_shopping_days, 0)              AS n_shopping_days,
            h.days_since_last,
            h.avg_price,
            CAST(h.customer_id IS NOT NULL AS INTEGER)  AS has_history,
            c.age,
            CAST(c.age IS NULL AS INTEGER)              AS age_missing,
            CASE WHEN c.fashion_news_frequency IN ('Regularly', 'Monthly') THEN 1 ELSE 0 END AS receives_news
        FROM feature_customers f
        LEFT JOIN history h ON f.customer_id = h.customer_id
        LEFT JOIN customers c ON f.customer_id = c.customer_id
        ORDER BY f.customer_id
    """).df()

def save_article_features(processed_dir: Path = PROCESSED_DIR, force: bool = False) -> Path:
    """Fit the encoder, encode the whole catalog and save both.

    Args:
        processed_dir: Folder with the Silver files, mappings and graph; outputs are written here.
        force: Rebuild even if the files already exist.

    Returns:
        Path of the feature matrix.

    Raises:
        FileNotFoundError: If the graph has not been built yet.
        RuntimeError: If existing features were built from a different graph or column list.
    """
    graph_manifest_path = processed_dir / GRAPH_MANIFEST_FILE
    if not graph_manifest_path.exists():
        raise FileNotFoundError("Graph not found; run `python -m src.data.graph` first")
    # The training articles come from the graph, so the features depend on its inputs.
    inputs = {
        "graph": json.loads(graph_manifest_path.read_text(encoding="utf-8"))["inputs"],
        "columns": list(ARTICLE_FEATURE_COLUMNS),
    }

    matrix_path = processed_dir / ARTICLE_MATRIX_FILE
    encoder_path = processed_dir / ARTICLE_ENCODER_FILE
    manifest_path = processed_dir / ARTICLE_MANIFEST_FILE
    if matrix_path.exists() and encoder_path.exists() and manifest_path.exists() and not force:
        if json.loads(manifest_path.read_text(encoding="utf-8"))["inputs"] != inputs:
            raise RuntimeError("Existing article features do not match the current graph or columns; use --force")
        logger.info("Skip article features: already built (use --force to rebuild)")
        return matrix_path

    articles = pd.read_parquet(processed_dir / "articles.parquet")
    article_index = pd.read_parquet(processed_dir / ARTICLE_INDEX_FILE)
    edges = pd.read_parquet(processed_dir / EDGES_FILE)

    ordered = order_articles(articles, article_index)
    # Training articles are those with at least one edge in the Period A graph.
    train_articles = ordered[ordered["article_idx"].isin(edges["article_idx"])]
    encoder = fit_article_encoder(train_articles)
    matrix = encode_articles(encoder, ordered)

    save_npz(matrix_path, matrix)
    joblib.dump(encoder, encoder_path)
    # The manifest is written last: its presence means both files are complete.
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": inputs,
        "scikit_learn_version": sklearn.__version__,
        "n_articles": matrix.shape[0],
        "n_features": matrix.shape[1],
        "n_training_articles": len(train_articles),
        "feature_names": encoder.get_feature_names_out().tolist(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "Wrote article features: %s articles x %s features (encoder fitted on %s articles)",
        f"{matrix.shape[0]:,}", matrix.shape[1], f"{len(train_articles):,}",
    )
    return matrix_path

def load_article_features(processed_dir: Path = PROCESSED_DIR) -> tuple[csr_matrix, OneHotEncoder]:
    """Load the saved feature matrix and encoder.

    Only load files produced by this project: a joblib file can execute code when opened.

    Args:
        processed_dir: Folder holding the feature files.

    Returns:
        The feature matrix (row i = article_idx i) and the fitted encoder.
    """
    return load_npz(processed_dir / ARTICLE_MATRIX_FILE).tocsr(), joblib.load(processed_dir / ARTICLE_ENCODER_FILE)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Build the article features.")
    parser.add_argument("--force", action="store_true", help="rebuild existing files")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    save_article_features(force=args.force)


if __name__ == "__main__":
    main()

