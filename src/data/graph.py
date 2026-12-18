"""Build the customer-article graph used to train GraphSAGE.

Input:  transactions.parquet, customer_index.parquet, article_index.parquet.
Output: one row per edge (customer_idx, article_idx, n_days).

Rules (see notebooks/04_graph_analysis.ipynb and PROJECT_STATUS.md):
    * Period A purchases only, so no later purchase can travel through the graph.
    * Sample customers only; all their articles, warm or not.
    * One edge per (customer, article) pair. ``n_days`` keeps how many different
      days the pair was bought.
    * Edges are stored in one direction (customer to article). The reverse edges
      needed for message passing are added when the graph is loaded by the model.
"""

import argparse
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from src.config import PROCESSED_DIR
from src.data.mappings import ARTICLE_INDEX_FILE, CUSTOMER_INDEX_FILE, MAPPING_MANIFEST_FILE
from src.data.settings import DataConfig, load_data_config

logger = logging.getLogger(__name__)

EDGES_FILE = "graph_edges.parquet"
GRAPH_MANIFEST_FILE = "graph_manifest.json"

def build_edges(
    con: duckdb.DuckDBPyConnection, config: DataConfig, end: date | None = None, start: date | None = None
) -> pd.DataFrame:  
    """Create the unique purchase edges from the history start up to an end date.

    Args:
        con: DuckDB connection with the views ``transactions``, ``customer_index``
            and ``article_index``.
        config: Validated data configuration.
        end: First day that must NOT be used. Default: the training cutoff (all of
            Period A). Early stopping passes the start of the holdout week instead.
        start: First day to use. Default: the history start. A later day gives a
        graph of recent purchases only.

    Returns:
        Table with ``customer_idx``, ``article_idx`` and ``n_days``, sorted by both indices.

    Raises:
        ValueError: If ``end`` is after the training cutoff.
    """
    end = end or config.train_cutoff
    start = start or config.history_start
    if end > config.train_cutoff:
        raise ValueError("The graph must not use purchases after the training cutoff")
    return con.execute(f"""
        SELECT c.customer_idx, a.article_idx, COUNT(DISTINCT t.t_dat) AS n_days
        FROM transactions t
        JOIN customer_index c ON t.customer_id = c.customer_id
        JOIN article_index a ON t.article_id = a.article_id
        WHERE t.t_dat >= DATE '{start}' AND t.t_dat < DATE '{end}'
        GROUP BY c.customer_idx, a.article_idx
        ORDER BY c.customer_idx, a.article_idx
    """).df()

def validate_edges(
    con: duckdb.DuckDBPyConnection, edges: pd.DataFrame, config: DataConfig, n_customers: int, n_articles: int
) -> None:
    """Check the edges before they are saved.

    Args:
        con: DuckDB connection with the same views as :func:`build_edges`.
        edges: Output of :func:`build_edges`.
        config: Validated data configuration.
        n_customers: Number of customer indices.
        n_articles: Number of article indices.

    Raises:
        ValueError: If a pair repeats, an index is invalid, or the edges do not
            match the purchases made before the cutoff.
    """
    if edges.duplicated(["customer_idx", "article_idx"]).any():
        raise ValueError("A customer-article pair has more than one edge")
    if not (edges["customer_idx"].between(0, n_customers - 1).all() and edges["article_idx"].between(0, n_articles - 1).all()):
        raise ValueError("Edge index outside the mappings")

    # Leakage guard: recount the purchase days with a separate query that uses the
    # training cutoff directly. A single later purchase in the graph breaks the equality.
    expected_pairs, expected_days = con.execute(f"""
        SELECT COUNT(DISTINCT (customer_id, article_id)), COUNT(*)
        FROM (
            SELECT DISTINCT t.customer_id, t.article_id, t.t_dat
            FROM transactions t
            JOIN customer_index c ON t.customer_id = c.customer_id
            WHERE t.t_dat >= DATE '{config.history_start}' AND t.t_dat < DATE '{config.train_cutoff}'
        )
    """).fetchall()[0]
    if len(edges) != expected_pairs or int(edges["n_days"].sum()) != expected_days:
        raise ValueError("Edges do not match the purchases before the training cutoff")

def save_edges(config: DataConfig, processed_dir: Path = PROCESSED_DIR, force: bool = False) -> Path:
    """Build, validate and save the graph edges.

    Args:
        config: Validated data configuration.
        processed_dir: Folder with the Silver files and mappings; output is written here.
        force: Rebuild even if the file already exists.

    Returns:
        Path of the edge file.

    Raises:
        FileNotFoundError: If the mappings have not been built yet.
        RuntimeError: If an existing file was built from different mappings or dates.
        ValueError: If validation fails.
    """
    mapping_manifest_path = processed_dir / MAPPING_MANIFEST_FILE
    if not mapping_manifest_path.exists():
        raise FileNotFoundError("Mappings not found; run `python -m src.data.mappings` first")
    mapping = json.loads(mapping_manifest_path.read_text(encoding="utf-8"))

    train = config.periods["retrieval_train"]
    inputs = {
        "customer_fingerprint_sha256": mapping["customer_fingerprint_sha256"],
        "article_fingerprint_sha256": mapping["article_fingerprint_sha256"],
        "history_start": str(train.start),
        "history_end": str(train.end),
    }

    edges_path = processed_dir / EDGES_FILE
    manifest_path = processed_dir / GRAPH_MANIFEST_FILE
    if edges_path.exists() and manifest_path.exists() and not force:
        if json.loads(manifest_path.read_text(encoding="utf-8"))["inputs"] != inputs:
            raise RuntimeError("Existing edges do not match the current mappings or dates; use --force")
        logger.info("Skip graph: already built (use --force to rebuild)")
        return edges_path

    con = duckdb.connect()
    try:
        for view, file_name in [
            ("transactions", "transactions.parquet"),
            ("customer_index", CUSTOMER_INDEX_FILE),
            ("article_index", ARTICLE_INDEX_FILE),
        ]:
            path = (processed_dir / file_name).as_posix().replace("'", "''")
            con.execute(f"CREATE VIEW {view} AS SELECT * FROM read_parquet('{path}')")
        edges = build_edges(con, config)
        validate_edges(con, edges, config, mapping["n_customers"], mapping["n_articles"])
    finally:
        con.close()

    # Write through a temporary name so a crash never leaves a half-written file.
    temp_path = edges_path.with_name(edges_path.name + ".tmp")
    edges.to_parquet(temp_path, index=False)
    temp_path.replace(edges_path)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": inputs,
        "n_edges": len(edges),
        "n_customers_with_edges": int(edges["customer_idx"].nunique()),
        "n_articles_with_edges": int(edges["article_idx"].nunique()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "Wrote %s edges between %s customers and %s articles",
        f"{len(edges):,}", f"{manifest['n_customers_with_edges']:,}", f"{manifest['n_articles_with_edges']:,}",
    )
    return edges_path

def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Build the customer-article graph.")
    parser.add_argument("--force", action="store_true", help="rebuild an existing file")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    save_edges(load_data_config(), force=args.force)


if __name__ == "__main__":
    main()