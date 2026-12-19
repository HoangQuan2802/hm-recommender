"""Score every model on its own and the two combined systems on one evaluation week.

All of them answer the same queries with the same metrics:

    popularity, repurchase, sasrec, graphsage   each source alone, no fallback:
                                                a query without a list scores zero
    weighted_rrf                                rank fusion of the four sources
    xgbranker                                   the full system

Input:  the pipeline outputs in ``data/processed/``, the saved models in ``artifacts/``
        and configs/fusion.yaml.
Output: ``reports/evaluation_<period>.json`` with aggregated numbers only (no customer
        or article data), and the same table on screen.

Week D is the final test and can be scored once: it needs ``--final`` and is refused
when its report already exists.

Usage (from the project root):
    python -m src.evaluation.compare                          # week C (validation)
    python -m src.evaluation.compare --period test --final    # week D, once
"""

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
import torch
import yaml

from src.config import CONFIGS_DIR, PROCESSED_DIR, PROJECT_ROOT
from src.data.settings import DataConfig, load_data_config
from src.data.temporal_split import QUERIES_FILE, TARGETS_FILE
from src.evaluation.evaluate import score_queries, summarize, targets_by_query
from src.ranking.article_features import build_article_features
from src.ranking.customer_features import build_customer_tables
from src.ranking.dataset import RANKING_TABLE, build_ranking_table
from src.ranking.ranker import rank_with_model
from src.ranking.train_ranker import MANIFEST_FILE, OUTPUT_DIR, load_ranker
from src.retrieval.fusion import rank_fusion, union_candidates
from src.retrieval.generate import generate_sources

logger = logging.getLogger(__name__)

FUSION_CONFIG_FILE = CONFIGS_DIR / "fusion.yaml"
REPORTS_DIR = PROJECT_ROOT / "reports"
LIST_LENGTH = 20
METRIC_COLUMNS = ("recall@10", "ndcg@10", "hit_rate@10", "mrr@10", "recall@20")


def report_path(period: str, final: bool, reports_dir: Path = REPORTS_DIR) -> Path:
    """Decide where the report of a period goes, protecting the final test.

    Args:
        period: ``"validation"`` or ``"test"``.
        final: The explicit confirmation needed for the test week.
        reports_dir: Folder of the reports.

    Returns:
        Path of the report file.

    Raises:
        ValueError: If the period is not one that may be evaluated.
        RuntimeError: If the test week is not confirmed or was already scored.
    """
    if period not in ("validation", "test"):
        raise ValueError("only the validation and test periods are evaluated")
    path = reports_dir / f"evaluation_{period}.json"
    if period == "test":
        if not final:
            raise RuntimeError("Week D is used once; pass --final when the system is frozen")
        if path.exists():
            raise RuntimeError(f"Week D has already been scored: {path}")
    return path


def summarize_systems(
    lists: dict[str, dict[str, list[str]]], targets: pd.DataFrame, queries: pd.DataFrame
) -> pd.DataFrame:
    """Average the metrics of every system over all queries and over every cohort.

    Args:
        lists: System name to ``{query_id: ranked article IDs}``; a missing query
            counts as an empty list.
        targets: Table with ``query_id`` and ``article_id``.
        queries: Table with ``query_id``, ``period`` and ``cohort``.

    Returns:
        Rows of ``system``, ``group``, ``n_queries`` and the metrics. ``group`` is
        ``all`` or a cohort; ``<system> (covered)`` repeats a system on only the
        queries it gave a list for.
    """
    answers = targets_by_query(targets)
    rows = []
    for system, ranked in lists.items():
        scores = score_queries({q: ranked.get(q, []) for q in queries["query_id"]}, answers, ks=(10, 20))
        views = [(system, scores)]
        covered = scores[scores["n_recommended"] > 0]
        if 0 < len(covered) < len(scores):
            views.append((f"{system} (covered)", covered))
        for name, part in views:
            subset = queries[queries["query_id"].isin(part["query_id"])]
            for column in ("period", "cohort"):
                table = summarize(part, subset, by=[column])
                for row in table.to_dict("records"):
                    group = "all" if column == "period" else row["cohort"]
                    rows.append({"system": name, "group": group, "n_queries": row["n_queries"],
                                 **{m: row[m] for m in METRIC_COLUMNS}})
    return pd.DataFrame(rows)


def recommend_all(
    con: duckdb.DuckDBPyConnection, config: DataConfig, cutoff, queries: pd.DataFrame,
    device: torch.device, processed_dir: Path = PROCESSED_DIR, chunk: int = 10_000,
) -> dict[str, dict[str, list[str]]]:
    """Produce the list of every system for every query.

    Targets are not passed in: nothing here can see what was bought.

    Args:
        con: DuckDB connection; views and tables are created on it.
        config: Data configuration.
        cutoff: First day of the period.
        queries: Table with ``query_id`` and ``customer_id``.
        device: Device for the two neural models.
        processed_dir: Folder with the pipeline outputs.
        chunk: Queries whose candidate table is built at once.

    Returns:
        System name to ``{query_id: ranked article IDs}``.
    """
    fusion = yaml.safe_load(FUSION_CONFIG_FILE.read_text(encoding="utf-8"))
    ranker = load_ranker()
    depth = json.loads((OUTPUT_DIR / MANIFEST_FILE).read_text(encoding="utf-8"))["inputs"]["settings"]["depth"]

    path = (processed_dir / "articles.parquet").as_posix().replace("'", "''")
    con.execute(f"CREATE OR REPLACE VIEW articles AS SELECT * FROM read_parquet('{path}')")
    customer_ids = queries["customer_id"].tolist()
    by_customer = generate_sources(con, config, cutoff, customer_ids, device, depth, processed_dir)
    sources = {
        name: {q: lists[c] for q, c in zip(queries["query_id"], queries["customer_id"]) if c in lists}
        for name, lists in by_customer.items()
    }
    build_article_features(con, cutoff, config.catalog_lookback_weeks)
    build_customer_tables(con, customer_ids, cutoff)

    lists = {name: {q: items[:LIST_LENGTH] for q, items in ranked.items()} for name, ranked in sources.items()}
    lists["weighted_rrf"], lists["xgbranker"] = {}, {}
    for start in range(0, len(queries), chunk):  # the full candidate table would not fit comfortably
        part = queries.iloc[start:start + chunk]
        union_candidates(con, {
            name: {q: ranked[q] for q in part["query_id"] if q in ranked} for name, ranked in sources.items()
        })
        lists["weighted_rrf"].update(rank_fusion(con, fusion["weights"], k=LIST_LENGTH, rrf_k=fusion["rrf_k"]))
        build_ranking_table(con, part)
        rows = con.execute(f"SELECT * FROM {RANKING_TABLE} ORDER BY query_id, article_id").df()
        lists["xgbranker"].update(rank_with_model(ranker, rows, k=LIST_LENGTH))
        logger.info("Ranked %s of %s queries", f"{start + len(part):,}", f"{len(queries):,}")
    return lists


def evaluate(period: str, final: bool = False) -> Path:
    """Score all systems on one period and write the report.

    Args:
        period: ``"validation"`` or ``"test"``.
        final: Confirmation for the test period.

    Returns:
        Path of the report.
    """
    path = report_path(period, final)  # refuse before any work is done
    config = load_data_config()
    cutoff = config.periods[period].start
    queries = pd.read_parquet(PROCESSED_DIR / QUERIES_FILE)
    queries = queries[queries["period"] == period].reset_index(drop=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    con = duckdb.connect()
    try:
        lists = recommend_all(con, config, cutoff, queries, device)
    finally:
        con.close()
    targets = pd.read_parquet(PROCESSED_DIR / TARGETS_FILE)
    table = summarize_systems(lists, targets[targets["query_id"].isin(queries["query_id"])], queries)

    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "period": period,
        "cutoff": str(cutoff),
        "n_queries": len(queries),
        "results": table.round(6).to_dict("records"),
    }
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temp_path.replace(path)

    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    logger.info("Report written to %s", path)
    return path


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Compare all recommenders on one week.")
    parser.add_argument("--period", default="validation", choices=["validation", "test"])
    parser.add_argument("--final", action="store_true", help="confirm the one-time evaluation of week D")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    evaluate(args.period, args.final)


if __name__ == "__main__":
    main()