"""Train GraphSAGE with the settings in ``configs/graphsage.yaml`` and save the result.

Input:  the data pipeline outputs in ``data/processed/`` and configs/graphsage.yaml.
Output: in ``artifacts/graphsage/``:
    model.pt       weights of the best epoch
    config.json    everything needed to rebuild the model and its inputs
    history.json   loss and holdout scores of every epoch
    manifest.json  inputs, best epoch and scores; written last, so its presence means
                   the other files are complete

The model learns from the purchases of the last weeks before the holdout week and is
frozen afterwards. Embeddings are not saved: they are computed at serving time from
the graph that exists then.

Usage (from the project root):
    python -m src.models.train_graphsage            # train if missing
    python -m src.models.train_graphsage --force    # train again
"""

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import torch
import yaml

from src.config import ARTIFACTS_DIR, CONFIGS_DIR, PROCESSED_DIR
from src.data.graph import GRAPH_MANIFEST_FILE, build_edges
from src.data.settings import DataConfig, load_data_config
from src.models.graph_data import N_CUSTOMER_FEATURES, ProfileScaler, load_graph_data
from src.models.graphsage import GraphSAGE
from src.models.graphsage_data import article_catalog, holdout_split
from src.models.graphsage_train import evaluate_holdout, train_graphsage

logger = logging.getLogger(__name__)

GRAPHSAGE_CONFIG_FILE = CONFIGS_DIR / "graphsage.yaml"
OUTPUT_DIR = ARTIFACTS_DIR / "graphsage"
MODEL_FILE = "model.pt"
CONFIG_FILE = "config.json"
HISTORY_FILE = "history.json"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class GraphSAGEConfig:
    """Validated GraphSAGE settings."""

    seed: int
    dim: int
    n_layers: int
    dropout: float
    window_weeks: int
    batch_size: int
    learning_rate: float
    n_negatives: int
    cold_customer_rate: float
    cold_article_rate: float
    max_epochs: int
    patience: int

    def __post_init__(self) -> None:
        """Reject impossible values early, with a clear message."""
        sizes = (self.dim, self.n_layers, self.window_weeks, self.batch_size, self.n_negatives, self.max_epochs, self.patience)
        if min(sizes) < 1:
            raise ValueError("sizes, epochs and patience must be positive")
        for rate in (self.dropout, self.cold_customer_rate, self.cold_article_rate):
            if not 0 <= rate < 1:
                raise ValueError("dropout and cold rates must be in [0, 1)")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")


def load_graphsage_config(path: Path = GRAPHSAGE_CONFIG_FILE) -> GraphSAGEConfig:
    """Read and validate the GraphSAGE settings.

    Args:
        path: YAML file with ``seed``, ``model``, ``graph`` and ``training`` sections.

    Returns:
        The validated settings.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return GraphSAGEConfig(seed=raw["seed"], **raw["model"], **raw["graph"], **raw["training"])


def load_graphsage(
    output_dir: Path = OUTPUT_DIR, device: str | torch.device = "cpu"
) -> tuple[GraphSAGE, ProfileScaler, int]:
    """Rebuild the trained model and the settings its inputs need.

    Args:
        output_dir: Folder written by :func:`train_and_save`.
        device: Where to put the model.

    Returns:
        The model in evaluation mode, the age scaler of the training customers and
        the number of weeks of purchases that form the graph.
    """
    saved = json.loads((output_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    model = GraphSAGE(**saved["model"])
    # weights_only=True: the file may contain tensors only, never arbitrary code.
    model.load_state_dict(torch.load(output_dir / MODEL_FILE, map_location=device, weights_only=True))
    return model.to(device).eval(), ProfileScaler(**saved["profile_scaler"]), saved["window_weeks"]


def train_and_save(
    config: GraphSAGEConfig,
    data_config: DataConfig,
    processed_dir: Path = PROCESSED_DIR,
    output_dir: Path = OUTPUT_DIR,
    force: bool = False,
) -> Path:
    """Train GraphSAGE and save the model, settings and training history.

    Args:
        config: GraphSAGE settings.
        data_config: Validated data configuration (holdout dates, catalog window).
        processed_dir: Folder with the pipeline outputs.
        output_dir: Folder for the artifacts.
        force: Train again even if artifacts already exist.

    Returns:
        Path of the saved weights.

    Raises:
        FileNotFoundError: If the graph has not been built yet.
        RuntimeError: If existing artifacts were trained on different data or settings.
    """
    graph_manifest_path = processed_dir / GRAPH_MANIFEST_FILE
    if not graph_manifest_path.exists():
        raise FileNotFoundError("Graph not found; run `python -m src.data.graph` first")
    holdout = data_config.periods["retrieval_holdout"]
    inputs = {
        "graph": json.loads(graph_manifest_path.read_text(encoding="utf-8"))["inputs"],
        "holdout": [str(holdout.start), str(holdout.end)],
        "catalog_lookback_weeks": data_config.catalog_lookback_weeks,
        "settings": asdict(config),
    }

    model_path, manifest_path = output_dir / MODEL_FILE, output_dir / MANIFEST_FILE
    if model_path.exists() and manifest_path.exists() and not force:
        if json.loads(manifest_path.read_text(encoding="utf-8"))["inputs"] != inputs:
            raise RuntimeError("Existing GraphSAGE artifacts do not match the current data or settings; use --force")
        logger.info("Skip training: artifacts already exist (use --force to train again)")
        return model_path

    graph = load_graph_data(processed_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    con = duckdb.connect()
    try:
        for name in ("transactions", "customer_index", "article_index"):
            path = (processed_dir / f"{name}.parquet").as_posix().replace("'", "''")
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path}')")
        history_edges, targets = holdout_split(con, data_config)
        window = build_edges(
            con, data_config, end=holdout.start, start=holdout.start - timedelta(weeks=config.window_weeks)
        )
        catalog = article_catalog(con, holdout.start, data_config.catalog_lookback_weeks, len(graph.article_x))
    finally:
        con.close()

    customer_x, article_x = graph.customer_x.to(device), graph.article_x.to(device)
    graph_edges = torch.tensor(window[["customer_idx", "article_idx"]].to_numpy().T, dtype=torch.long, device=device)
    answers = {int(c): set(g.tolist()) for c, g in targets.groupby("customer_idx")["article_idx"]}
    seen = {int(c): set(g.tolist()) for c, g in history_edges.groupby("customer_idx")["article_idx"]}
    catalog = torch.from_numpy(catalog).to(device)
    logger.info("Training on %s edges; early stopping on %s holdout customers", f"{graph_edges.shape[1]:,}", f"{len(answers):,}")

    torch.manual_seed(config.seed)
    model_kwargs = {
        "customer_dim": N_CUSTOMER_FEATURES, "article_dim": article_x.shape[1],
        "dim": config.dim, "n_layers": config.n_layers, "dropout": config.dropout,
    }
    model = GraphSAGE(**model_kwargs).to(device)
    history, best_epoch = train_graphsage(
        model, customer_x, article_x, graph_edges, answers, seen, catalog,
        batch_size=config.batch_size, learning_rate=config.learning_rate,
        cold_customer_rate=config.cold_customer_rate, cold_article_rate=config.cold_article_rate,
        n_negatives=config.n_negatives, max_epochs=config.max_epochs, patience=config.patience,
    )
    best_scores = evaluate_holdout(model, customer_x, article_x, graph_edges, answers, seen, catalog)

    # Write through temporary names so a crash never leaves a half-written file.
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_path = model_path.with_name(model_path.name + ".tmp")
    torch.save(model.state_dict(), temp_path)
    temp_path.replace(model_path)
    (output_dir / CONFIG_FILE).write_text(
        json.dumps(
            {"model": model_kwargs, "profile_scaler": asdict(graph.scaler), "window_weeks": config.window_weeks},
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / HISTORY_FILE).write_text(json.dumps(history, indent=2), encoding="utf-8")
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": inputs,
        "torch_version": torch.__version__,
        "device": str(device),
        "n_graph_edges": int(graph_edges.shape[1]),
        "n_holdout_customers": len(answers),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_holdout_scores": best_scores,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Saved model of epoch %d to %s", best_epoch, output_dir)
    return model_path


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Train and save GraphSAGE.")
    parser.add_argument("--force", action="store_true", help="train again even if artifacts exist")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train_and_save(load_graphsage_config(), load_data_config(), force=args.force)


if __name__ == "__main__":
    main()