"""Build the evaluation queries and their targets for periods B, C and D.

A *query* is one request for recommendations: a customer, a cutoff date and the
answer the customer later gave. This module defines the queries once, so
popularity, SASRec, GraphSAGE, rank fusion and XGBRanker are all scored on
exactly the same questions and answers.

Definitions (see PROJECT_STATUS.md):
    * One query per customer who buys at least once inside a period.
    * ``cutoff`` is the first day of the period: only transactions strictly
      before it may be used as history.
    * ``target_date`` is the customer's first shopping day inside the period,
      and the targets are the distinct articles bought on that day.
      Because it is the first shopping day, no purchase lies between the cutoff
      and the target date, so history before the cutoff equals history before the target.
    * ``cohort`` describes the customer relative to the frozen training sample:
        warm                 customer is in the training sample
        unseen_few_shot      not in the sample, 1..few_shot_max_days shopping days before the cutoff
        unseen_rich_history  not in the sample, more shopping days than that
        new_no_history       no purchase at all before the cutoff

Input:  transactions.parquet, sample_customers.parquet, sample_manifest.json.
Output: queries.parquet, query_targets.parquet, queries_manifest.json in ``data/processed/``.

Usage (from the project root):
    python -m src.data.temporal_split            # build if missing
    python -m src.data.temporal_split --force    # rebuild
"""

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from src.config import PROCESSED_DIR
from src.data.sampling import MANIFEST_FILE as SAMPLE_MANIFEST_FILE
from src.data.sampling import SAMPLE_FILE
from src.data.settings import DataConfig, load_data_config

logger = logging.getLogger(__name__)

# Periods that contain queries. Period A is training data and has none.
EVALUATION_PERIODS = ("ranker", "validation", "test")

QUERIES_FILE = "queries.parquet"
TARGETS_FILE = "query_targets.parquet"
QUERIES_MANIFEST_FILE = "queries_manifest.json"


def build_queries(con: duckdb.DuckDBPyConnection, config: DataConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the queries and targets of every evaluation period.

    Args:
        con: DuckDB connection with two views: ``transactions`` (all purchases) and
            ``sample`` (the training-sample customers).
        config: Validated data configuration.

    Returns:
        A table with one row per query and a table with one row per (query, target article).
    """
    query_frames, target_frames = [], []
    for name in EVALUATION_PERIODS:
        period = config.periods[name]
        window = period.sql_filter("t_dat")

        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE window_tx AS
            SELECT customer_id, article_id, t_dat FROM transactions WHERE {window}
        """)
        # The first shopping day of every customer who buys inside the period.
        con.execute("""
            CREATE OR REPLACE TEMP TABLE first_day AS
            SELECT customer_id, MIN(t_dat) AS target_date FROM window_tx GROUP BY customer_id
        """)
        query_frames.append(con.execute(f"""
            WITH history AS (
                -- Everything before the cutoff, over the whole data (not only the training window).
                SELECT customer_id, COUNT(DISTINCT t_dat) AS n_history_days
                FROM transactions
                WHERE t_dat < DATE '{period.start}'
                GROUP BY customer_id
            )
            SELECT
                '{name}_' || f.customer_id                 AS query_id,
                f.customer_id,
                '{name}'                                   AS period,
                DATE '{period.start}'                      AS cutoff,
                f.target_date,
                COALESCE(h.n_history_days, 0)              AS n_history_days,
                CASE WHEN f.customer_id IN (SELECT customer_id FROM sample) THEN 'warm'
                     WHEN COALESCE(h.n_history_days, 0) = 0 THEN 'new_no_history'
                     WHEN h.n_history_days <= {int(config.few_shot_max_days)} THEN 'unseen_few_shot'
                     ELSE 'unseen_rich_history' END         AS cohort
            FROM first_day f
            LEFT JOIN history h USING (customer_id)
        """).df())
        # The answer: distinct articles bought on the target date.
        target_frames.append(con.execute(f"""
            SELECT DISTINCT '{name}_' || w.customer_id AS query_id, w.article_id
            FROM window_tx w
            JOIN first_day f ON w.customer_id = f.customer_id AND w.t_dat = f.target_date
        """).df())

    queries = pd.concat(query_frames, ignore_index=True).sort_values("query_id", ignore_index=True)
    targets = pd.concat(target_frames, ignore_index=True).sort_values(["query_id", "article_id"], ignore_index=True)
    return queries, targets


def validate_queries(
    con: duckdb.DuckDBPyConnection, queries: pd.DataFrame, targets: pd.DataFrame, config: DataConfig
) -> None:
    """Check the queries for leakage and consistency.

    Args:
        con: DuckDB connection with the ``transactions`` and ``sample`` views.
        queries: Output of :func:`build_queries`.
        targets: Output of :func:`build_queries`.
        config: Validated data configuration.

    Raises:
        ValueError: If any check fails.
    """
    con.register("queries_view", queries)
    con.register("targets_view", targets)

    def count(sql: str) -> int:
        return con.execute(sql).fetchall()[0][0]

    problems = []
    if queries["query_id"].duplicated().any():
        problems.append("duplicated query_id")

    # Every target must be a real purchase by that customer on the target date.
    n = count("""
        SELECT COUNT(*) FROM targets_view t
        JOIN queries_view q USING (query_id)
        ANTI JOIN transactions x
          ON x.customer_id = q.customer_id AND x.article_id = t.article_id AND x.t_dat = q.target_date
    """)
    if n:
        problems.append(f"{n} targets are not purchases made on the target date")

    # Every query needs at least one target.
    n = count("SELECT COUNT(*) FROM queries_view q ANTI JOIN targets_view t USING (query_id)")
    if n:
        problems.append(f"{n} queries have no target")

    # The target date must lie inside its own period, never before the cutoff.
    for name in EVALUATION_PERIODS:
        period = config.periods[name]
        n = count(f"""
            SELECT COUNT(*) FROM queries_view
            WHERE period = '{name}' AND NOT (target_date >= DATE '{period.start}' AND target_date < DATE '{period.end}')
        """)
        if n:
            problems.append(f"{n} {name} queries have a target date outside the period")

    # A customer flagged as having no history must really have none before the cutoff.
    n = count("""
        SELECT COUNT(*) FROM queries_view q
        JOIN transactions x ON x.customer_id = q.customer_id AND x.t_dat < q.cutoff
        WHERE q.cohort = 'new_no_history'
    """)
    if n:
        problems.append(f"{n} new_no_history rows have earlier purchases")

    # Warm customers are exactly the members of the training sample.
    n = count("""
        SELECT COUNT(*) FROM queries_view q
        WHERE (q.cohort = 'warm') <> (q.customer_id IN (SELECT customer_id FROM sample))
    """)
    if n:
        problems.append(f"{n} queries have a cohort that contradicts the training sample")

    con.unregister("queries_view")
    con.unregister("targets_view")
    if problems:
        raise ValueError("Query validation failed: " + "; ".join(problems))


def _query_settings(config: DataConfig) -> dict:
    """Pick the configuration values that influence the queries.

    Args:
        config: Validated data configuration.

    Returns:
        Values stored in the manifest and compared to detect stale queries.
    """
    return {
        "periods": {name: [str(config.periods[name].start), str(config.periods[name].end)] for name in EVALUATION_PERIODS},
        "few_shot_max_days": config.few_shot_max_days,
    }


def build_query_tables(config: DataConfig, processed_dir: Path = PROCESSED_DIR, force: bool = False) -> Path:
    """Build, validate and save the queries and targets.

    Args:
        config: Validated data configuration.
        processed_dir: Folder with the Silver files; outputs are written here too.
        force: Rebuild even if the files already exist.

    Returns:
        Path of the queries file.

    Raises:
        FileNotFoundError: If the customer sample has not been built yet.
        RuntimeError: If existing queries do not match the current sample or settings.
        ValueError: If validation fails.
    """
    sample_manifest_path = processed_dir / SAMPLE_MANIFEST_FILE
    if not ((processed_dir / SAMPLE_FILE).exists() and sample_manifest_path.exists()):
        raise FileNotFoundError("Customer sample not found; run `python -m src.data.sampling` first")
    sample_fingerprint = json.loads(sample_manifest_path.read_text(encoding="utf-8"))["sample_fingerprint_sha256"]

    queries_path = processed_dir / QUERIES_FILE
    manifest_path = processed_dir / QUERIES_MANIFEST_FILE
    settings = _query_settings(config)
    if queries_path.exists() and manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing["sample_fingerprint_sha256"] != sample_fingerprint or existing["settings"] != settings:
            raise RuntimeError("Existing queries do not match the current sample or settings; use --force")
        logger.info("Skip queries: already built (use --force to rebuild)")
        return queries_path

    def sql_path(name: str) -> str:
        return (processed_dir / name).as_posix().replace("'", "''")

    con = duckdb.connect()
    try:
        con.execute(f"CREATE VIEW transactions AS SELECT * FROM read_parquet('{sql_path('transactions.parquet')}')")
        con.execute(f"CREATE VIEW sample AS SELECT * FROM read_parquet('{sql_path(SAMPLE_FILE)}')")
        queries, targets = build_queries(con, config)
        validate_queries(con, queries, targets, config)
    finally:
        con.close()

    # Write through temporary names so a crash never leaves a half-written file.
    for file_name, table in [(QUERIES_FILE, queries), (TARGETS_FILE, targets)]:
        temp_path = processed_dir / (file_name + ".tmp")
        table.to_parquet(temp_path, index=False)
        temp_path.replace(processed_dir / file_name)

    counts = queries.groupby(["period", "cohort"]).size()
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": settings,
        "sample_fingerprint_sha256": sample_fingerprint,
        "n_queries": len(queries),
        "n_targets": len(targets),
        "queries_per_period_and_cohort": {f"{period}/{cohort}": int(n) for (period, cohort), n in counts.items()},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info("Wrote %s queries and %s targets", f"{len(queries):,}", f"{len(targets):,}")
    for (period, cohort), n in counts.items():
        logger.info("  %-10s %-20s %s", period, cohort, f"{n:,}")
    return queries_path


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Build evaluation queries and targets.")
    parser.add_argument("--force", action="store_true", help="rebuild existing files")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_query_tables(load_data_config(), force=args.force)


if __name__ == "__main__":
    main()