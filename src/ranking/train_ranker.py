"""Train the ranker with the settings in ``configs/ranker.yaml`` and save the result.

Input:  the data pipeline outputs in ``data/processed/``, the trained SASRec and
        GraphSAGE models in ``artifacts/`` and configs/ranker.yaml.
Output: in ``artifacts/ranker/``:
    model.json     the fitted XGBoost model
    manifest.json  inputs, training summary and feature importance; written last, so
                   its presence means the model file is complete

Usage (from the project root):
    python -m src.ranking.train_ranker            # train if missing
    python -m src.ranking.train_ranker --force    # train again
"""

import argparse
import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
import torch
import xgboost as xgb
import yaml

from src.config import ARTIFACTS_DIR, CONFIGS_DIR, PROCESSED_DIR
from src.data.settings import DataConfig, load_data_config
from src.data.temporal_split import QUERIES_FILE, QUERIES_MANIFEST_FILE, TARGETS_FILE
from src.ranking.article_features import build_article_features
from src.ranking.customer_features import build_customer_tables
from src.ranking.dataset import FEATURE_COLUMNS, RANKING_TABLE, build_ranking_table
from src.ranking.ranker import train_ranker as fit_ranker
from src.retrieval.fusion import union_candidates
from src.retrieval.generate import generate_sources

logger = logging.getLogger(__name__)

RANKER_CONFIG_FILE = CONFIGS_DIR / "ranker.yaml"
OUTPUT_DIR = ARTIFACTS_DIR / "ranker"
MODEL_FILE = "model.json"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class RankerConfig:
    """Validated ranker settings."""

    seed: int
    n_queries: int
    depth: int
    validation_share: float
    n_estimators: int
    learning_rate: float
    max_depth: int
    min_child_weight: float
    subsample: float
    colsample_bytree: float
    early_stopping_rounds: int

    def __post_init__(self) -> None:
        """Reject impossible values early, with a clear message."""
        if min(self.n_queries, self.depth, self.n_estimators, self.max_depth, self.early_stopping_rounds) < 1:
            raise ValueError("counts, depth and rounds must be positive")
        if not 0 < self.validation_share < 1:
            raise ValueError("validation_share must be between 0 and 1")
        if not (0 < self.subsample <= 1 and 0 < self.colsample_bytree <= 1 and self.learning_rate > 0):
            raise ValueError("subsample and colsample_bytree must be in (0, 1], learning_rate positive")

    def model_params(self) -> dict:
        """The settings that XGBoost takes."""
        names = ("n_estimators", "learning_rate", "max_depth", "min_child_weight", "subsample",
                 "colsample_bytree", "early_stopping_rounds")
        return {name: getattr(self, name) for name in names}


def load_ranker_config(path: Path = RANKER_CONFIG_FILE) -> RankerConfig:
    """Read and validate the ranker settings.

    Args:
        path: YAML file with ``seed``, ``data`` and ``model`` sections.

    Returns:
        The validated settings.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return RankerConfig(seed=raw["seed"], **raw["data"], **raw["model"])


def build_period_table(
    con: duckdb.DuckDBPyConnection, config: DataConfig, cutoff: date, queries: pd.DataFrame,
    targets: pd.DataFrame | None, device: torch.device, depth: int, processed_dir: Path = PROCESSED_DIR,
) -> None:
    """Run the whole path from customers to the table ``ranking_rows``.

    Args:
        con: DuckDB connection; views and tables are created on it.
        config: Data configuration.
        cutoff: First day that must NOT be used.
        queries: Table with ``query_id`` and ``customer_id``, one query per customer.
        targets: What was bought (training), or None (scoring).
        device: Device for the two neural models.
        depth: Candidates asked from every source.
        processed_dir: Folder with the pipeline outputs.
    """
    path = (processed_dir / "articles.parquet").as_posix().replace("'", "''")
    con.execute(f"CREATE OR REPLACE VIEW articles AS SELECT * FROM read_parquet('{path}')")
    customer_ids = queries["customer_id"].tolist()
    by_customer = generate_sources(con, config, cutoff, customer_ids, device, depth, processed_dir)
    union_candidates(con, {
        name: {q: lists[c] for q, c in zip(queries["query_id"], queries["customer_id"]) if c in lists}
        for name, lists in by_customer.items()
    })
    build_article_features(con, cutoff, config.catalog_lookback_weeks)
    build_customer_tables(con, customer_ids, cutoff)
    build_ranking_table(con, queries, targets)


def load_ranker(output_dir: Path = OUTPUT_DIR) -> xgb.XGBRanker:
    """Load the saved ranker.

    Args:
        output_dir: Folder written by :func:`train_and_save`.

    Returns:
        The model, ready to score.

    Raises:
        RuntimeError: If it was trained with another list of features.
    """
    manifest = json.loads((output_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    if manifest["inputs"]["features"] != list(FEATURE_COLUMNS):
        raise RuntimeError("The saved ranker expects other features; train it again with --force")
    model = xgb.XGBRanker()
    model.load_model(output_dir / MODEL_FILE)
    return model


def _file_hash(path: Path) -> str:
    """SHA-256 of a file, to notice that a retrieval model has changed."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_and_save(
    config: RankerConfig,
    data_config: DataConfig,
    processed_dir: Path = PROCESSED_DIR,
    output_dir: Path = OUTPUT_DIR,
    force: bool = False,
) -> Path:
    """Build the week-B table, fit the ranker and save it.

    Args:
        config: Ranker settings.
        data_config: Validated data configuration (the ranker period).
        processed_dir: Folder with the pipeline outputs.
        output_dir: Folder for the artifacts.
        force: Train again even if artifacts already exist.

    Returns:
        Path of the saved model.

    Raises:
        FileNotFoundError: If the queries or a retrieval model are missing.
        RuntimeError: If existing artifacts were trained on other inputs or settings.
    """
    queries_manifest = processed_dir / QUERIES_MANIFEST_FILE
    retrieval_models = {name: ARTIFACTS_DIR / name / "model.pt" for name in ("sasrec", "graphsage")}
    missing = [str(p) for p in [queries_manifest, *retrieval_models.values()] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Run the earlier pipeline steps first; missing: {', '.join(missing)}")

    period = data_config.periods["ranker"]
    saved_queries = json.loads(queries_manifest.read_text(encoding="utf-8"))
    inputs = {
        "settings": asdict(config),
        "period": [str(period.start), str(period.end)],
        "queries": {key: saved_queries[key] for key in ("settings", "sample_fingerprint_sha256")},
        "retrieval_models": {name: _file_hash(path) for name, path in retrieval_models.items()},
        "features": list(FEATURE_COLUMNS),
    }
    model_path, manifest_path = output_dir / MODEL_FILE, output_dir / MANIFEST_FILE
    if model_path.exists() and manifest_path.exists() and not force:
        if json.loads(manifest_path.read_text(encoding="utf-8"))["inputs"] != inputs:
            raise RuntimeError("Existing ranker does not match the current data, models or settings; use --force")
        logger.info("Skip training: artifacts already exist (use --force to train again)")
        return model_path

    queries = pd.read_parquet(processed_dir / QUERIES_FILE)
    queries = queries[queries["period"] == "ranker"].reset_index(drop=True)
    queries = queries.sample(min(config.n_queries, len(queries)), random_state=config.seed).reset_index(drop=True)
    targets = pd.read_parquet(processed_dir / TARGETS_FILE)
    targets = targets[targets["query_id"].isin(queries["query_id"])]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    con = duckdb.connect()
    try:
        logger.info("Building candidates and features for %s week-B queries", f"{len(queries):,}")
        build_period_table(con, data_config, period.start, queries, targets, device, config.depth, processed_dir)
        frame = con.execute(f"SELECT * FROM {RANKING_TABLE} ORDER BY query_id, article_id").df()
    finally:
        con.close()

    logger.info("Fitting XGBRanker on %s rows", f"{len(frame):,}")
    model, summary = fit_ranker(
        frame, validation_share=config.validation_share, seed=config.seed, **config.model_params()
    )

    # Write through temporary names so a crash never leaves a half-written file.
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_path = model_path.with_name("model.tmp.json")  # XGBoost picks the format from the ending
    model.save_model(temp_path)
    temp_path.replace(model_path)
    importance = sorted(zip(FEATURE_COLUMNS, model.feature_importances_.tolist()), key=lambda item: -item[1])
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": inputs,
        "xgboost_version": xgb.__version__,
        "n_rows": len(frame),
        "summary": summary,
        "feature_importance": {name: round(value, 4) for name, value in importance},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Saved ranker to %s: %s", output_dir, summary)
    return model_path


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Train and save the ranker.")
    parser.add_argument("--force", action="store_true", help="train again even if artifacts exist")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train_and_save(load_ranker_config(), load_data_config(), force=args.force)


if __name__ == "__main__":
    main()