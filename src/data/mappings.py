"""Mappings between external IDs and the integer indices used by the models.

External IDs (``customer_id``, ``article_id``) are strings that must never be
altered: ``article_id`` keeps its leading zeros. Models need small integer
indices instead (row numbers of embedding matrices). This module builds the
translation tables once, saves them, and loads them again, so SASRec,
GraphSAGE, FAISS and the API all use exactly the same numbering.

Important: the mappings are shared, the embeddings are NOT. Row 42 of the
SASRec item matrix and row 42 of the GraphSAGE item matrix describe the same
article, but their vectors live in two different, unrelated spaces.

Three index spaces are built:
    * customers      0..N-1, the customers of the training sample.
    * articles       0..M-1, every article in the catalog metadata.
    * sasrec_items   1..W, warm articles only. Index 0 is reserved for padding.

Customers outside the sample (unseen users) have no index here. They get
temporary indices at inference time.

Input:  sample_customers.parquet, sample_manifest.json, articles.parquet, transactions.parquet.
Output: customer_index.parquet, article_index.parquet, sasrec_item_index.parquet,
        mapping_manifest.json (all in ``data/processed/``).

Usage (from the project root):
    python -m src.data.mappings            # build if missing
    python -m src.data.mappings --force    # rebuild
"""

import argparse
import hashlib
import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from src.config import PROCESSED_DIR
from src.data.sampling import MANIFEST_FILE as SAMPLE_MANIFEST_FILE
from src.data.sampling import SAMPLE_FILE
from src.data.settings import DataConfig, load_data_config

logger = logging.getLogger(__name__)

PAD_INDEX = 0  # SASRec padding index; real SASRec items start at 1

CUSTOMER_INDEX_FILE = "customer_index.parquet"
ARTICLE_INDEX_FILE = "article_index.parquet"
SASREC_INDEX_FILE = "sasrec_item_index.parquet"
MAPPING_MANIFEST_FILE = "mapping_manifest.json"


class IdMap:
    """A bidirectional mapping between external string IDs and integer indices.

    Indices are contiguous and start at ``offset``. The position of an ID in the
    original list decides its index, so the order of ``ids`` is part of the contract.
    """

    def __init__(self, ids: Sequence[str], offset: int = 0) -> None:
        """Create the mapping.

        Args:
            ids: External IDs; the i-th ID receives index ``i + offset``.
            offset: Index of the first ID (1 when index 0 is reserved for padding).

        Raises:
            ValueError: If the IDs are not unique.
        """
        if len(set(ids)) != len(ids):
            raise ValueError("IDs must be unique")
        self._ids = tuple(ids)
        self.offset = offset
        self._id_to_index = {external_id: position + offset for position, external_id in enumerate(self._ids)}

    def __len__(self) -> int:
        """Return the number of mapped IDs."""
        return len(self._ids)

    def __contains__(self, external_id: str) -> bool:
        """Tell whether an external ID has an index."""
        return external_id in self._id_to_index

    def to_index(self, external_id: str) -> int | None:
        """Look up the index of one ID.

        Args:
            external_id: External ID.

        Returns:
            The index, or None if the ID is unknown.
        """
        return self._id_to_index.get(external_id)

    def to_id(self, index: int) -> str:
        """Look up the external ID of one index.

        Args:
            index: Integer index.

        Returns:
            The external ID.

        Raises:
            IndexError: If the index is outside the mapped range.
        """
        position = index - self.offset
        if not 0 <= position < len(self._ids):
            raise IndexError(f"Index {index} is outside the mapping")
        return self._ids[position]

    def encode(self, external_ids: Iterable[str]) -> list[int]:
        """Convert many IDs to indices, dropping unknown IDs.

        Unknown IDs are skipped, never replaced by a fake index. The caller
        decides what an empty result means (for example a popularity fallback).

        Args:
            external_ids: External IDs, in order.

        Returns:
            Indices of the known IDs, keeping their order.
        """
        return [self._id_to_index[i] for i in external_ids if i in self._id_to_index]

    def to_frame(self, id_column: str, index_column: str) -> pd.DataFrame:
        """Export the mapping as a two-column table.

        Args:
            id_column: Name of the external ID column.
            index_column: Name of the index column.

        Returns:
            A table with one row per ID.
        """
        indices = range(self.offset, self.offset + len(self._ids))
        return pd.DataFrame({index_column: list(indices), id_column: list(self._ids)})

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, id_column: str, index_column: str, offset: int = 0) -> "IdMap":
        """Rebuild a mapping from a saved table and verify it.

        Args:
            frame: Table with the ID and index columns.
            id_column: Name of the external ID column.
            index_column: Name of the index column.
            offset: Expected first index.

        Returns:
            The restored mapping.

        Raises:
            ValueError: If the indices are not exactly offset, offset+1, ...
        """
        ordered = frame.sort_values(index_column)
        expected = list(range(offset, offset + len(ordered)))
        if ordered[index_column].tolist() != expected:
            raise ValueError(f"{index_column} must be contiguous starting at {offset}")
        return cls(ordered[id_column].tolist(), offset=offset)


@dataclass(frozen=True)
class Mappings:
    """All mappings of the project.

    Attributes:
        customers: Training-sample customers (indices from 0).
        articles: All catalog articles (indices from 0).
        sasrec_items: Warm articles (indices from 1; 0 is padding).
    """

    customers: IdMap
    articles: IdMap
    sasrec_items: IdMap


def _fingerprint(ids: Sequence[str]) -> str:
    """Hash an ordered list of IDs.

    Args:
        ids: IDs in index order.

    Returns:
        SHA-256 hex digest; it changes if any ID or the order changes.
    """
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def _mapping_settings(config: DataConfig) -> dict:
    """Pick the configuration values that influence the mappings.

    Args:
        config: Validated data configuration.

    Returns:
        Values stored in the manifest and compared to detect stale mappings.
    """
    train = config.periods["retrieval_train"]
    return {
        "warm_min_purchases": config.warm_min_purchases,
        "history_start": str(train.start),
        "history_end": str(train.end),
    }


def build_mappings(config: DataConfig, processed_dir: Path = PROCESSED_DIR, force: bool = False) -> Mappings:
    """Build and save the mappings, or load them if they already exist.

    Args:
        config: Validated data configuration.
        processed_dir: Folder with the Silver files; outputs are written here too.
        force: Rebuild even if the mappings already exist.

    Returns:
        The mappings.

    Raises:
        FileNotFoundError: If the customer sample has not been built yet.
        RuntimeError: If existing mappings do not match the current sample or settings.
    """
    sample_path = processed_dir / SAMPLE_FILE
    sample_manifest_path = processed_dir / SAMPLE_MANIFEST_FILE
    if not (sample_path.exists() and sample_manifest_path.exists()):
        raise FileNotFoundError("Customer sample not found; run `python -m src.data.sampling` first")
    sample_fingerprint = json.loads(sample_manifest_path.read_text(encoding="utf-8"))["sample_fingerprint_sha256"]

    manifest_path = processed_dir / MAPPING_MANIFEST_FILE
    settings = _mapping_settings(config)
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Mappings are only valid for the exact sample and settings they were built from.
        if existing["sample_fingerprint_sha256"] != sample_fingerprint or existing["settings"] != settings:
            raise RuntimeError("Existing mappings do not match the current sample or settings; use --force")
        logger.info("Skip mappings: already built (use --force to rebuild)")
        return load_mappings(processed_dir)

    def sql_path(name: str) -> str:
        return (processed_dir / name).as_posix().replace("'", "''")

    con = duckdb.connect()
    try:
        # Views give the Parquet files short names for the queries below.
        for view, file_name in [
            ("sample", SAMPLE_FILE),
            ("transactions", "transactions.parquet"),
            ("article_metadata", "articles.parquet"),
        ]:
            con.execute(f"CREATE VIEW {view} AS SELECT * FROM read_parquet('{sql_path(file_name)}')")

        # Every list is sorted, so the numbering never depends on file or row order.
        customer_ids = con.execute("SELECT customer_id FROM sample ORDER BY customer_id").df()["customer_id"].tolist()

        # Purchase counts inside Period A for the sample customers only.
        # (The count includes the last week of Period A, which is reserved for early stopping.
        # This only decides which articles get an embedding row, not any training target.)
        history_filter = config.periods["retrieval_train"].sql_filter("t_dat")
        articles = con.execute(f"""
            WITH counts AS (
                SELECT article_id, COUNT(*) AS n_train_purchases
                FROM transactions SEMI JOIN sample USING (customer_id)
                WHERE {history_filter}
                GROUP BY article_id
            )
            SELECT a.article_id, COALESCE(c.n_train_purchases, 0) AS n_train_purchases
            FROM article_metadata a
            LEFT JOIN counts c USING (article_id)
            ORDER BY a.article_id
        """).df()
    finally:
        con.close()

    articles["is_warm"] = articles["n_train_purchases"] >= config.warm_min_purchases
    warm_ids = articles.loc[articles["is_warm"], "article_id"].tolist()

    mappings = Mappings(
        customers=IdMap(customer_ids, offset=0),
        articles=IdMap(articles["article_id"].tolist(), offset=0),
        sasrec_items=IdMap(warm_ids, offset=1),
    )

    # Save each table through a temporary name so a crash never leaves a half-written file.
    tables = {
        CUSTOMER_INDEX_FILE: mappings.customers.to_frame("customer_id", "customer_idx"),
        ARTICLE_INDEX_FILE: mappings.articles.to_frame("article_id", "article_idx").assign(
            n_train_purchases=articles["n_train_purchases"].to_numpy(), is_warm=articles["is_warm"].to_numpy()
        ),
        SASREC_INDEX_FILE: mappings.sasrec_items.to_frame("article_id", "sasrec_idx"),
    }
    for file_name, table in tables.items():
        temp_path = processed_dir / (file_name + ".tmp")
        table.to_parquet(temp_path, index=False)
        temp_path.replace(processed_dir / file_name)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": settings,
        "sample_fingerprint_sha256": sample_fingerprint,
        "n_customers": len(mappings.customers),
        "n_articles": len(mappings.articles),
        "n_sasrec_items": len(mappings.sasrec_items),
        "customer_fingerprint_sha256": _fingerprint(customer_ids),
        "article_fingerprint_sha256": _fingerprint(articles["article_id"].tolist()),
        "sasrec_fingerprint_sha256": _fingerprint(warm_ids),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info(
        "Wrote mappings: %s customers, %s articles, %s warm articles",
        f"{len(mappings.customers):,}", f"{len(mappings.articles):,}", f"{len(mappings.sasrec_items):,}",
    )
    return mappings


def load_mappings(processed_dir: Path = PROCESSED_DIR) -> Mappings:
    """Load the saved mappings and check that they are consistent.

    Args:
        processed_dir: Folder holding the mapping files.

    Returns:
        The mappings.

    Raises:
        ValueError: If a file is corrupt or the mappings contradict each other.
    """
    customers = IdMap.from_frame(pd.read_parquet(processed_dir / CUSTOMER_INDEX_FILE), "customer_id", "customer_idx")
    articles = IdMap.from_frame(pd.read_parquet(processed_dir / ARTICLE_INDEX_FILE), "article_id", "article_idx")
    sasrec_items = IdMap.from_frame(
        pd.read_parquet(processed_dir / SASREC_INDEX_FILE), "article_id", "sasrec_idx", offset=1
    )

    # Every SASRec item must be a catalog article, otherwise the spaces cannot be linked.
    unknown = [item for item in sasrec_items._ids if item not in articles]
    if unknown:
        raise ValueError(f"{len(unknown)} SASRec items are missing from the article mapping")
    return Mappings(customers=customers, articles=articles, sasrec_items=sasrec_items)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Build the ID mappings.")
    parser.add_argument("--force", action="store_true", help="rebuild existing mappings")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_mappings(load_data_config(), force=args.force)


if __name__ == "__main__":
    main()