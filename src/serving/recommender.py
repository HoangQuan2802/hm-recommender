"""Recommend articles to one customer at a time with the evaluated system.

The batch pipeline and this class run the same functions in the same order:
four candidate sources, their union, the ranking features and the saved XGBRanker.
The difference is only when the work happens:

    once, at start-up   load the models, build the indexes, compute popularity and
                        the article features
    every request       read the customer's history, collect candidates, build the
                        customer features and rank

Looking up one customer in 31 million purchases would scan the whole file. The
service therefore keeps a copy of the purchases sorted by customer
(``data/processed/transactions_by_customer.parquet``): DuckDB then reads only the
block that holds the customer. Same rows, so the answers do not change.

The service answers as of one fixed cutoff date, by default the day after the last
purchase in the data: everything known is history, the answer is about the next day.

Usage (from the project root):
    python -m src.serving.recommender               # time one customer of every cohort
    python -m src.serving.recommender --check 200   # also compare with the batch pipeline

The command prints counts and timings only, never customer or article data.
"""

import argparse
import json
import logging
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import torch
import xgboost as xgb

from src.config import PROCESSED_DIR
from src.data.settings import DataConfig, load_data_config
from src.data.temporal_split import QUERIES_FILE
from src.ranking.article_features import build_article_features
from src.ranking.customer_features import build_customer_tables
from src.ranking.dataset import RANKING_TABLE, SOURCES, build_ranking_table
from src.ranking.ranker import rank_with_model
from src.ranking.train_ranker import MANIFEST_FILE, OUTPUT_DIR, load_ranker
from src.retrieval.fusion import union_candidates
from src.retrieval.generate import Source, prepare_sources

logger = logging.getLogger(__name__)

MAX_ITEMS = 100  # longest list a request may ask for
SORTED_FILE = "transactions_by_customer.parquet"


def sort_by_customer(processed_dir: Path = PROCESSED_DIR) -> Path:
    """Write the purchases sorted by customer, unless an up-to-date copy exists.

    Args:
        processed_dir: Folder with ``transactions.parquet``; the copy is written next to it.

    Returns:
        Path of the sorted copy.
    """
    source, target = processed_dir / "transactions.parquet", processed_dir / SORTED_FILE
    if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
        return target
    logger.info("Sorting the purchases by customer (first start only)")
    temp = target.with_name(target.name + ".tmp")  # never leave a half-written file behind
    read, write = (p.as_posix().replace("'", "''") for p in (source, temp))
    con = duckdb.connect()
    try:
        # Small row groups: a lookup of one customer then reads little else.
        con.execute(f"""
            COPY (SELECT * FROM read_parquet('{read}') ORDER BY customer_id, t_dat, article_id)
            TO '{write}' (FORMAT parquet, ROW_GROUP_SIZE 100000)
        """)
    finally:
        con.close()
    temp.replace(target)
    return target


@dataclass(frozen=True)
class Item:
    """One recommended article.

    Attributes:
        article_id: The article.
        rank: Position in the list, 1 = best.
        sources: Candidate sources that proposed it.
    """

    article_id: str
    rank: int
    sources: tuple[str, ...]


@dataclass(frozen=True)
class Recommendation:
    """The answer to one request.

    Attributes:
        customer_id: Who was asked about.
        cohort: ``warm``, ``unseen_rich_history``, ``unseen_few_shot`` or ``new_no_history``.
        cutoff: The answer uses only purchases before this day.
        items: Articles, best first.
    """

    customer_id: str
    cohort: str
    cutoff: date
    items: tuple[Item, ...]


class Recommender:
    """The loaded system, ready to answer requests."""

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        cutoff: date,
        sources: Mapping[str, Source],
        ranker: xgb.XGBRanker,
        few_shot_max_days: int,
    ) -> None:
        """Assemble a recommender from parts that are already prepared.

        Use :meth:`load` to build them from the files of the project.

        Args:
            con: Connection with the views ``transactions``, ``customers``, ``articles``
                and ``customer_index`` and the table ``article_ranking_features``.
            cutoff: First day that must NOT be used.
            sources: Prepared candidate sources, one per name in ``SOURCES``.
            ranker: Fitted ranker.
            few_shot_max_days: Shopping days up to which an unseen customer is "few-shot".
        """
        self.con = con
        self.cutoff = cutoff
        self.sources = dict(sources)
        self.ranker = ranker
        self.few_shot_max_days = few_shot_max_days
        # One DuckDB connection holds the per-request tables, so requests take turns.
        self.lock = threading.Lock()

    @classmethod
    def load(
        cls,
        config: DataConfig | None = None,
        cutoff: date | None = None,
        device: str = "cpu",
        processed_dir: Path = PROCESSED_DIR,
    ) -> "Recommender":
        """Load the models and prepare everything that does not depend on the customer.

        Args:
            config: Data configuration; read from ``configs/data.yaml`` when omitted.
            cutoff: First day that must NOT be used; by default the day after the last purchase.
            device: Device for the two neural models.
            processed_dir: Folder with the pipeline outputs.

        Returns:
            A ready recommender.
        """
        config = config or load_data_config()
        con = duckdb.connect()
        path = (processed_dir / "transactions.parquet").as_posix().replace("'", "''")
        if cutoff is None:
            last_day = con.execute(f"SELECT MAX(t_dat) FROM read_parquet('{path}')").fetchall()[0][0]
            cutoff = pd.Timestamp(last_day).date() + timedelta(days=1)
        articles = (processed_dir / "articles.parquet").as_posix().replace("'", "''")
        con.execute(f"CREATE VIEW articles AS SELECT * FROM read_parquet('{articles}')")

        # The candidate depth must be the one the ranker was trained with.
        manifest = json.loads((OUTPUT_DIR / MANIFEST_FILE).read_text(encoding="utf-8"))
        depth = manifest["inputs"]["settings"]["depth"]
        sources = prepare_sources(con, config, cutoff, torch.device(device), depth, processed_dir)
        build_article_features(con, cutoff, config.catalog_lookback_weeks)

        # From here on every query is about one customer: read the sorted copy.
        ordered = sort_by_customer(processed_dir).as_posix().replace("'", "''")
        con.execute(f"CREATE OR REPLACE VIEW transactions AS SELECT * FROM read_parquet('{ordered}')")
        return cls(con, cutoff, sources, load_ranker(), config.few_shot_max_days)

    def cohort(self, customer_id: str) -> str:
        """Describe what the system knows about a customer (same rules as the evaluation).

        Args:
            customer_id: Customer; an unknown ID is a new customer.

        Returns:
            The cohort name.
        """
        warm = self.con.execute(
            "SELECT COUNT(*) FROM customer_index WHERE customer_id = ?", [customer_id]
        ).fetchall()[0][0]
        if warm:
            return "warm"
        days = self.con.execute(
            f"SELECT COUNT(DISTINCT t_dat) FROM transactions WHERE customer_id = ? AND t_dat < DATE '{self.cutoff}'",
            [customer_id],
        ).fetchall()[0][0]
        if days == 0:
            return "new_no_history"
        return "unseen_few_shot" if days <= self.few_shot_max_days else "unseen_rich_history"

    def recommend(self, customer_id: str, k: int = 10) -> Recommendation:
        """Rank articles for one customer.

        Args:
            customer_id: Customer to serve; may be unknown.
            k: Length of the list, 1 to ``MAX_ITEMS``.

        Returns:
            The ranked articles with the sources that proposed them.

        Raises:
            ValueError: If the customer ID is empty or ``k`` is out of range.
        """
        if not customer_id:
            raise ValueError("customer_id must not be empty")
        if not 1 <= k <= MAX_ITEMS:
            raise ValueError(f"k must be between 1 and {MAX_ITEMS}")

        with self.lock:
            # A single customer is one query, named after the customer.
            lists = {name: self.sources[name](self.con, [customer_id]) for name in SOURCES}
            union_candidates(self.con, lists)
            build_customer_tables(self.con, [customer_id], self.cutoff)
            build_ranking_table(self.con, pd.DataFrame({"query_id": [customer_id], "customer_id": [customer_id]}))
            rows = self.con.execute(f"SELECT * FROM {RANKING_TABLE} ORDER BY query_id, article_id").df()
            ranked = rank_with_model(self.ranker, rows, k=k).get(customer_id, [])
            cohort = self.cohort(customer_id)

        proposed = rows.set_index("article_id")[[f"{name}_rank" for name in SOURCES]].notna()
        items = tuple(
            Item(article_id, rank, tuple(name for name in SOURCES if proposed.at[article_id, f"{name}_rank"]))
            for rank, article_id in enumerate(ranked, start=1)
        )
        return Recommendation(customer_id, cohort, self.cutoff, items)


def check_parity(config: DataConfig, n_customers: int, processed_dir: Path = PROCESSED_DIR) -> tuple[int, int]:
    """Compare one-by-one answers with the batch pipeline on week C.

    Args:
        config: Data configuration.
        n_customers: Week C customers to compare, spread over the cohorts.
        processed_dir: Folder with the pipeline outputs.

    Returns:
        Number of identical lists and number of customers compared.
    """
    from src.evaluation.compare import recommend_all

    cutoff = config.periods["validation"].start
    queries = pd.read_parquet(processed_dir / QUERIES_FILE)
    queries = queries[queries["period"] == "validation"]
    queries = queries.groupby("cohort").head(max(1, n_customers // queries["cohort"].nunique()))
    queries = queries.reset_index(drop=True)

    con = duckdb.connect()
    try:  # CPU on both sides: GPU results are not bit-identical between runs
        batch = recommend_all(con, config, cutoff, queries, torch.device("cpu"), processed_dir)["xgbranker"]
    finally:
        con.close()
    service = Recommender.load(config, cutoff, "cpu", processed_dir)
    same = sum(
        [item.article_id for item in service.recommend(customer_id, k=10).items] == batch.get(query_id, [])[:10]
        for query_id, customer_id in zip(queries["query_id"], queries["customer_id"])
    )
    return same, len(queries)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Time the recommender and check it against the batch pipeline.")
    parser.add_argument("--check", type=int, default=0, help="number of customers to compare with the batch pipeline")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_data_config()

    start = time.perf_counter()
    service = Recommender.load(config)
    print(f"loaded in {time.perf_counter() - start:.1f} s, cutoff {service.cutoff}")

    queries = pd.read_parquet(PROCESSED_DIR / QUERIES_FILE)
    examples = queries[queries["period"] == "test"].groupby("cohort").head(5)
    customers = [(c, cid) for c, cid in zip(examples["cohort"], examples["customer_id"])]
    customers += [("unknown_id", "not-a-customer")]
    timings: dict[str, list[float]] = {}
    for label, customer_id in customers:
        start = time.perf_counter()
        answer = service.recommend(customer_id, k=10)
        timings.setdefault(label, []).append((time.perf_counter() - start) * 1000)
        assert len(answer.items) == 10, f"{label}: only {len(answer.items)} items"
    for label, values in timings.items():
        print(f"{label:<20} {len(values)} requests, median {sorted(values)[len(values) // 2]:.0f} ms")

    if args.check:
        same, total = check_parity(config, args.check)
        print(f"identical to the batch pipeline: {same} of {total}")


if __name__ == "__main__":
    main()