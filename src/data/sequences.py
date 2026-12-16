"""Build the purchase sequences used to train SASRec.

Input:  transactions.parquet, customer_index.parquet, sasrec_item_index.parquet.
Output: one row per sample customer with the ordered SASRec item indices.

Rules (decided in notebooks/03_sequence_analysis.ipynb, see PROJECT_STATUS.md):
    * Period A purchases only.
    * Sample customers and warm articles only.
    * Copies of the same article on the same day are merged into one.
      Buying it again on another day is kept.
    * The data has no time of day, so items bought on the same day are ordered by
      article_id. This order is a documented modeling approximation.
"""
import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from src.config import PROCESSED_DIR
from src.data.mappings import ARTICLE_INDEX_FILE, CUSTOMER_INDEX_FILE, MAPPING_MANIFEST_FILE, SASREC_INDEX_FILE
from src.data.settings import DataConfig, load_data_config

logger = logging.getLogger(__name__)

SEQUENCES_FILE = "sequences.parquet"
SEQUENCES_MANIFEST_FILE = "sequences_manifest.json"

def build_sequences(con: duckdb.DuckDBPyConnection, config: DataConfig) -> pd.DataFrame:

    """Create one ordered item sequence per customer.

    Sequences are stored in full length. Cutting to the model's maximum length and
    padding belong to the model's data loader, not to this data step.

    Args:
        con: DuckDB connection with the views ``transactions``, ``customer_index``
            and ``sasrec_items``.
        config: Validated data configuration.

    Returns:
        Table with ``customer_idx``, ``item_sequence`` (SASRec indices, oldest first)
        and ``date_sequence`` (the purchase date of each item, same order).
    """
    period_a = config.periods["retrieval_train"].sql_filter("t.t_dat")
    return con.execute(f"""
        WITH history AS (
            -- DISTINCT merges copies of one article bought on the same day.
            -- The joins also filter: only sample customers and warm articles have an index.
            SELECT DISTINCT c.customer_idx, t.t_dat, t.article_id, s.sasrec_idx
            FROM transactions t
            JOIN customer_index c ON t.customer_id = c.customer_id
            JOIN sasrec_items s ON t.article_id = s.article_id
            WHERE {period_a} 
        )
        SELECT
            customer_idx,
            LIST(sasrec_idx ORDER BY t_dat, article_id) AS item_sequence,
            LIST(t_dat ORDER BY t_dat, article_id)      AS date_sequence
        FROM history
        GROUP BY customer_idx
        ORDER BY customer_idx
    """).df()

def validate_sequences(sequences: pd.DataFrame, config: DataConfig, n_sasrec_items: int) -> None:
    """Check the sequences before they are saved.

    Args:
        sequences: Output of :func:`build_sequences`.
        config: Validated data configuration.
        n_sasrec_items: Size of the SASRec item vocabulary.

    Raises:
        ValueError: If a customer repeats, a date reaches Period B, or an index is invalid.
    """
    if sequences["customer_idx"].duplicated().any():
        raise ValueError("A customer has more than one sequence")

    items = sequences["item_sequence"].explode()
    dates = pd.to_datetime(sequences["date_sequence"].explode())
    if len(items) != len(dates):
        raise ValueError("Item and date sequences have different lengths")
    # Index 0 is reserved for padding, so it must never appear as a real item.
    if items.min() < 1 or items.max() > n_sasrec_items:
        raise ValueError("Item index outside the SASRec vocabulary")
    # Leakage guard: nothing from the ranker period or later may be in a sequence.
    if dates.max() >= pd.Timestamp(config.train_cutoff):
        raise ValueError(f"Sequence contains a date on or after the cutoff {config.train_cutoff}")

def save_sequences(config: DataConfig, processed_dir: Path = PROCESSED_DIR, force: bool = False) -> Path:
    """Build, validate and save the SASRec sequences.

    Args:
        config: Validated data configuration.
        processed_dir: Folder with the Silver files and mappings; output is written here.
        force: Rebuild even if the file already exists.

    Returns:
        Path of the sequences file.

    Raises:
        FileNotFoundError: If the mappings have not been built yet.
        RuntimeError: If an existing file was built from different mappings or dates.
        ValueError: If validation fails.
    """
    mapping_manifest_path = processed_dir / MAPPING_MANIFEST_FILE
    if not mapping_manifest_path.exists():
        raise FileNotFoundError("Mappings not found; run `python -m src.data.mappings` first")
    mapping = json.loads(mapping_manifest_path.read_text(encoding="utf-8"))

    # Everything the sequences depend on: who, which items, which numbering, which dates.
    train = config.periods["retrieval_train"]
    inputs = {
        "customer_fingerprint_sha256": mapping["customer_fingerprint_sha256"],
        "article_fingerprint_sha256": mapping["article_fingerprint_sha256"],
        "sasrec_fingerprint_sha256": mapping["sasrec_fingerprint_sha256"],
        "history_start": str(train.start),
        "history_end": str(train.end),
    }

    sequences_path = processed_dir / SEQUENCES_FILE
    manifest_path = processed_dir / SEQUENCES_MANIFEST_FILE
    if sequences_path.exists() and manifest_path.exists() and not force:
        if json.loads(manifest_path.read_text(encoding="utf-8"))["inputs"] != inputs:
            raise RuntimeError("Existing sequences do not match the current mappings or dates; use --force")
        logger.info("Skip sequences: already built (use --force to rebuild)")
        return sequences_path

    con = duckdb.connect()
    try:
        for view, file_name in [
            ("transactions", "transactions.parquet"),
            ("customer_index", CUSTOMER_INDEX_FILE),
            ("sasrec_items", SASREC_INDEX_FILE),
        ]:
            path = (processed_dir / file_name).as_posix().replace("'", "''")
            con.execute(f"CREATE VIEW {view} AS SELECT * FROM read_parquet('{path}')")
        sequences = build_sequences(con, config)
    finally:
        con.close()
    validate_sequences(sequences, config, mapping["n_sasrec_items"])

    # Write through a temporary name so a crash never leaves a half-written file.
    temp_path = sequences_path.with_name(sequences_path.name + ".tmp")
    sequences.to_parquet(temp_path, index=False)
    temp_path.replace(sequences_path)

    n_items = int(sequences["item_sequence"].str.len().sum())
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": inputs,
        "within_day_order": "article_id",
        "same_day_copies": "merged",
        "n_sequences": len(sequences),
        "n_items": n_items,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote %s sequences with %s items", f"{len(sequences):,}", f"{n_items:,}")
    return sequences_path

def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Build the SASRec sequences.")
    parser.add_argument("--force", action="store_true", help="rebuild an existing file")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    save_sequences(load_data_config(), force=args.force)


if __name__ == "__main__":
    main()

    