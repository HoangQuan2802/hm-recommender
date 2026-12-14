"""Ingest the raw H&M CSV files into typed Parquet files (Bronze -> Silver).

Input:  articles.csv, customers.csv, transactions_train.csv in ``data/raw/``.
Output: articles.parquet, customers.parquet, transactions.parquet in
        ``data/processed/``.

This layer only fixes data types and file format. No row is filtered, removed
or deduplicated: repeated purchases are real customer behaviour.

Usage (from the project root):
    python -m src.data.ingestion            # build the files that are missing
    python -m src.data.ingestion --force    # rebuild everything
"""

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from src.config import PROCESSED_DIR, RAW_DIR

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TableSpec:
    """Describe how one raw CSV file becomes one Parquet file.

    Attributes:
        source: File name of the raw CSV.
        target: File name of the Parquet output.
        required_columns: Columns that must exist for the pipeline to work.
        column_types: DuckDB types to force. Other columns stay as text.
        unique_key: Primary key column, or None for event tables.
    """

    source: str
    target: str
    required_columns: tuple[str, ...]
    column_types: dict[str, str] = field(default_factory=dict)
    unique_key: str | None = None


# The schema contract of the Silver layer. Everything not listed in
# column_types is kept as VARCHAR, which preserves leading zeros in IDs/codes.
TABLES = (
    TableSpec(
        source="articles.csv",
        target="articles.parquet",
        required_columns=("article_id", "product_type_name", "product_group_name"),
        unique_key="article_id",
    ),
    TableSpec(
        source="customers.csv",
        target="customers.parquet",
        required_columns=("customer_id", "age", "club_member_status"),
        column_types={"FN": "DOUBLE", "Active": "DOUBLE", "age": "SMALLINT"},
        unique_key="customer_id",
    ),
    TableSpec(
        source="transactions_train.csv",
        target="transactions.parquet",
        required_columns=("t_dat", "customer_id", "article_id", "price", "sales_channel_id"),
        column_types={"t_dat": "DATE", "price": "DOUBLE", "sales_channel_id": "TINYINT"},
        # A transaction table has no primary key: the same row may legitimately repeat.
        unique_key=None,
    ),
)


def _sql_path(path: Path) -> str:
    """Turn a path into a quoted SQL string literal.

    Args:
        path: File system path.

    Returns:
        The path with forward slashes, wrapped in single quotes and escaped.
    """
    escaped = path.as_posix().replace("'", "''")
    return f"'{escaped}'"


def _read_csv_sql(csv_path: Path, spec: TableSpec) -> str:
    """Build the DuckDB expression that reads one raw CSV with the right types.

    Args:
        csv_path: Location of the raw CSV file.
        spec: Schema description of the table.

    Returns:
        A ``read_csv(...)`` SQL expression.

    Raises:
        ValueError: If a required column is missing from the CSV header.
    """
    con = duckdb.connect()
    # Read only the header first, so a wrong file fails fast with a clear message.
    header = [
        row[0]
        for row in con.execute(
            f"DESCRIBE SELECT * FROM read_csv({_sql_path(csv_path)}, header=true, all_varchar=true)"
        ).fetchall()
    ]
    con.close()

    missing = set(spec.required_columns) - set(header)
    if missing:
        raise ValueError(f"{csv_path.name} is missing required columns: {sorted(missing)}")

    # Declare a type for every column instead of letting DuckDB guess from a sample.
    columns = ", ".join(f"'{name}': '{spec.column_types.get(name, 'VARCHAR')}'" for name in header)
    return f"read_csv({_sql_path(csv_path)}, header=true, auto_detect=false, delim=',', quote='\"', escape='\"', columns={{{columns}}})"


def _validate(con: duckdb.DuckDBPyConnection, parquet_path: Path, spec: TableSpec) -> int:
    """Check the written Parquet file.

    Args:
        con: Open DuckDB connection.
        parquet_path: File to check.
        spec: Schema description of the table.

    Returns:
        Number of rows in the file.

    Raises:
        ValueError: If the table is empty or its primary key is null or duplicated.
    """
    source = f"read_parquet({_sql_path(parquet_path)})"
    n_rows = con.execute(f"SELECT COUNT(*) FROM {source}").fetchone()[0]
    if n_rows == 0:
        raise ValueError(f"{spec.target} is empty")

    if spec.unique_key:
        # COUNT(DISTINCT) ignores NULLs, so this catches both nulls and duplicates.
        n_keys = con.execute(f"SELECT COUNT(DISTINCT {spec.unique_key}) FROM {source}").fetchone()[0]
        if n_keys != n_rows:
            raise ValueError(f"{spec.target}: {spec.unique_key} has null or duplicated values")

    return n_rows


def ingest_table(
    spec: TableSpec,
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    force: bool = False,
) -> Path:
    """Convert one raw CSV file into a validated Parquet file.

    Args:
        spec: Schema description of the table.
        raw_dir: Folder holding the raw CSV files.
        processed_dir: Folder receiving the Parquet files.
        force: Rebuild the file even if it already exists.

    Returns:
        Path of the Parquet file.

    Raises:
        FileNotFoundError: If the raw CSV does not exist.
        ValueError: If schema or data validation fails.
    """
    csv_path = raw_dir / spec.source
    parquet_path = processed_dir / spec.target

    if parquet_path.exists() and not force:
        logger.info("Skip %s: already exists (use --force to rebuild)", spec.target)
        return parquet_path
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw file not found: {csv_path}")

    processed_dir.mkdir(parents=True, exist_ok=True)
    # Write to a temporary name first. A crashed or invalid run then never leaves
    # a broken file that the next run would skip as "already done".
    temp_path = parquet_path.with_name(parquet_path.name + ".tmp")

    con = duckdb.connect()
    try:
        con.execute(
            f"COPY (SELECT * FROM {_read_csv_sql(csv_path, spec)}) "
            f"TO {_sql_path(temp_path)} (FORMAT parquet, COMPRESSION zstd)"
        )
        n_rows = _validate(con, temp_path, spec)
        temp_path.replace(parquet_path)
    finally:
        con.close()
        temp_path.unlink(missing_ok=True)  # no-op after a successful rename

    logger.info("Wrote %s: %s rows", spec.target, f"{n_rows:,}")
    return parquet_path


def main() -> None:
    """Command line entry point: ingest every table."""
    parser = argparse.ArgumentParser(description="Convert raw CSV files to Parquet.")
    parser.add_argument("--force", action="store_true", help="rebuild existing Parquet files")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for spec in TABLES:
        ingest_table(spec, force=args.force)


if __name__ == "__main__":
    main()