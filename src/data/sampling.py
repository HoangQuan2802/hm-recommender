"""Select the customer sample used to train the retrieval models.

Input:  ``transactions.parquet`` and ``customers.parquet`` in ``data/processed/``
        plus the settings in ``configs/data.yaml``.
Output: ``sample_customers.parquet`` (the chosen customers) and
        ``sample_manifest.json`` (how the sample was built, for reproducibility).

Rules (see PROJECT_STATUS.md):
    * Sample customers, never individual transactions, so purchase sequences stay intact.
    * Eligibility uses Period A only (before the Period B cutoff), so no future
      information decides who is selected.
    * Selection is reproducible: customers are ordered by a hash of their ID and the seed.

Usage (from the project root):
    python -m src.data.sampling            # build the sample if it does not exist
    python -m src.data.sampling --force    # rebuild it
"""

import argparse
import hashlib
import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from src.config import PROCESSED_DIR
from src.data.settings import DataConfig, load_data_config

logger = logging.getLogger(__name__)

SAMPLE_FILE = "sample_customers.parquet"
MANIFEST_FILE = "sample_manifest.json"


def _config_as_json(config: DataConfig) -> dict:
    """Convert the configuration to plain JSON types (dates become strings).

    Args:
        config: Validated data configuration.

    Returns:
        A dictionary that can be stored in the manifest and compared later.
    """
    return json.loads(json.dumps(asdict(config), default=str))


def select_sample(con: duckdb.DuckDBPyConnection, config: DataConfig) -> tuple[pd.DataFrame, int]:
    """Choose the sample customers from Period A.

    Args:
        con: DuckDB connection that has a ``transactions`` view.
        config: Validated data configuration.

    Returns:
        The sampled customers (``customer_id``, ``n_shopping_days``) and the number
        of eligible customers before sampling.
    """
    # Only Period A rows are visible here: eligibility cannot depend on later weeks.
    history_filter = config.periods["retrieval_train"].sql_filter("t_dat")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE eligible AS
        SELECT customer_id, COUNT(DISTINCT t_dat) AS n_shopping_days
        FROM transactions
        WHERE {history_filter}
        GROUP BY customer_id
        HAVING COUNT(DISTINCT t_dat) >= {int(config.min_shopping_days)}
    """)
    n_eligible = con.execute("SELECT COUNT(*) FROM eligible").fetchall()[0][0]

    # Ordering by a hash looks random but is fully reproducible. customer_id breaks
    # the (extremely unlikely) hash ties so the order is always deterministic.
    sample = con.execute(f"""
        SELECT customer_id, n_shopping_days
        FROM eligible
        ORDER BY md5(customer_id || '-{int(config.seed)}'), customer_id
        LIMIT {int(config.n_customers)}
    """).df()
    return sample, n_eligible


def _validate_sample(
    con: duckdb.DuckDBPyConnection, sample: pd.DataFrame, config: DataConfig, customers_path: Path
) -> None:
    """Check the sample before it is saved.

    Args:
        con: DuckDB connection.
        sample: The selected customers.
        config: Validated data configuration.
        customers_path: Location of ``customers.parquet``.

    Raises:
        ValueError: If the size is wrong, IDs repeat, or a customer has no metadata row.
    """
    if len(sample) != config.n_customers:
        raise ValueError(f"Expected {config.n_customers} customers, found {len(sample)} (too few eligible?)")
    if sample["customer_id"].duplicated().any():
        raise ValueError("Sample contains duplicated customer IDs")

    con.register("sample_view", sample)
    escaped = customers_path.as_posix().replace("'", "''")
    n_without_metadata = con.execute(
        f"SELECT COUNT(*) FROM sample_view ANTI JOIN read_parquet('{escaped}') USING (customer_id)"
    ).fetchall()[0][0]
    con.unregister("sample_view")
    if n_without_metadata:
        raise ValueError(f"{n_without_metadata} sampled customers are missing from customers.parquet")


def build_sample(config: DataConfig, processed_dir: Path = PROCESSED_DIR, force: bool = False) -> Path:
    """Build the customer sample and its manifest.

    Args:
        config: Validated data configuration.
        processed_dir: Folder with the Silver files; outputs are written here too.
        force: Rebuild even if the sample already exists.

    Returns:
        Path of the sample file.

    Raises:
        RuntimeError: If an existing sample was built with a different configuration.
        ValueError: If validation fails.
    """
    sample_path = processed_dir / SAMPLE_FILE
    manifest_path = processed_dir / MANIFEST_FILE

    if sample_path.exists() and manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Never silently reuse a sample that belongs to a different experiment design.
        if existing["config"] != _config_as_json(config):
            raise RuntimeError("Existing sample was built with a different configuration; use --force")
        logger.info("Skip sampling: %s already exists (use --force to rebuild)", SAMPLE_FILE)
        return sample_path

    transactions_path = processed_dir / "transactions.parquet"
    escaped = transactions_path.as_posix().replace("'", "''")
    con = duckdb.connect()
    try:
        con.execute(f"CREATE VIEW transactions AS SELECT * FROM read_parquet('{escaped}')")
        sample, n_eligible = select_sample(con, config)
        _validate_sample(con, sample, config, processed_dir / "customers.parquet")

        # Size of the history the retrieval models will actually train on.
        con.register("sample_view", sample)
        history_filter = config.periods["retrieval_train"].sql_filter("t_dat")
        n_history_transactions = con.execute(
            f"SELECT COUNT(*) FROM transactions SEMI JOIN sample_view USING (customer_id) WHERE {history_filter}"
        ).fetchall()[0][0]
        n_source_transactions = con.execute("SELECT COUNT(*) FROM transactions").fetchall()[0][0]
    finally:
        con.close()

    # The fingerprint changes if even one customer differs, so two runs can be compared at a glance.
    fingerprint = hashlib.sha256("\n".join(sorted(sample["customer_id"])).encode()).hexdigest()

    # Write the data file through a temporary name so a crash never leaves a broken file.
    temp_path = sample_path.with_name(sample_path.name + ".tmp")
    sample.to_parquet(temp_path, index=False)
    temp_path.replace(sample_path)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duckdb_version": duckdb.__version__,
        "config": _config_as_json(config),
        "n_eligible_customers": n_eligible,
        "n_sample_customers": len(sample),
        "n_history_transactions": n_history_transactions,
        "n_source_transactions": n_source_transactions,
        "sample_fingerprint_sha256": fingerprint,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info(
        "Wrote %s: %s of %s eligible customers, %s history transactions",
        SAMPLE_FILE, f"{len(sample):,}", f"{n_eligible:,}", f"{n_history_transactions:,}",
    )
    return sample_path


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Build the customer sample.")
    parser.add_argument("--force", action="store_true", help="rebuild an existing sample")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_sample(load_data_config(), force=args.force)


if __name__ == "__main__":
    main()