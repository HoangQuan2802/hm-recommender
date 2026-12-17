"""Train SASRec with the settings in ``configs/sasrec.yaml`` and save the result.

Input:  sequences.parquet and the manifests from the data pipeline, configs/sasrec.yaml.
Output: in ``artifacts/sasrec/``:
    model.pt       weights of the best epoch
    config.json    everything needed to rebuild the model (settings + number of items)
    history.json   loss and holdout scores of every epoch
    manifest.json  inputs, best epoch and scores; written last, so its presence means
                   the other files are complete

Only the part of Period A before the holdout week is used for learning (see
sasrec_data.py). The model is frozen afterwards.

Usage (from the project root):
    python -m src.models.train_sasrec            # train if missing
    python -m src.models.train_sasrec --force    # train again
"""

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.config import ARTIFACTS_DIR, CONFIGS_DIR, PROCESSED_DIR
from src.data.mappings import MAPPING_MANIFEST_FILE
from src.data.sequences import SEQUENCES_FILE, SEQUENCES_MANIFEST_FILE
from src.data.settings import DataConfig, load_data_config
from src.models.sasrec import SASRec
from src.models.sasrec_data import HoldoutDataset, NextItemDataset, split_by_date
from src.models.sasrec_train import evaluate_holdout, train_sasrec

logger = logging.getLogger(__name__)

SASREC_CONFIG_FILE = CONFIGS_DIR / "sasrec.yaml"
OUTPUT_DIR = ARTIFACTS_DIR / "sasrec"
MODEL_FILE = "model.pt"
CONFIG_FILE = "config.json"
HISTORY_FILE = "history.json"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class SASRecConfig:
    """Validated SASRec settings (frozen: nothing can change them after loading)."""

    seed: int
    dim: int
    n_blocks: int
    n_heads: int
    dropout: float
    max_len: int
    batch_size: int
    learning_rate: float
    max_epochs: int
    patience: int
    monitor: str

    def __post_init__(self) -> None:
        """Reject impossible values early, with a clear message."""
        if self.dim % self.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if min(self.dim, self.n_blocks, self.n_heads, self.max_len, self.batch_size, self.max_epochs, self.patience) < 1:
            raise ValueError("sizes, epochs and patience must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.monitor not in ("recall", "ndcg", "new_recall"):
            raise ValueError("monitor must be one of: recall, ndcg, new_recall")

    @property
    def model_kwargs(self) -> dict:
        """Arguments of :class:`SASRec` (besides the number of items)."""
        return {"max_len": self.max_len, "dim": self.dim, "n_blocks": self.n_blocks,
                "n_heads": self.n_heads, "dropout": self.dropout}

def load_sasrec_config(path: Path = SASREC_CONFIG_FILE) -> SASRecConfig:
    """Read and validate the SASRec settings.

    Args:
        path: YAML file with ``seed``, ``model`` and ``training`` sections.

    Returns:
        The validated settings.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return SASRecConfig(seed=raw["seed"], **raw["model"], **raw["training"])


def load_sasrec(output_dir: Path = OUTPUT_DIR, device: str | torch.device = "cpu") -> SASRec:
    """Rebuild the trained model from the saved files.

    Args:
        output_dir: Folder written by :func:`train_and_save`.
        device: Where to put the model.

    Returns:
        The model in evaluation mode, holding the weights of the best epoch.
    """
    saved = json.loads((output_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    model = SASRec(saved["n_items"], **saved["model"])
    # weights_only=True: the file may contain tensors only, never arbitrary code.
    model.load_state_dict(torch.load(output_dir / MODEL_FILE, map_location=device, weights_only=True))
    return model.to(device).eval()

def train_and_save(
    config: SASRecConfig,
    data_config: DataConfig,
    processed_dir: Path = PROCESSED_DIR,
    output_dir: Path = OUTPUT_DIR,
    force: bool = False,
) -> Path:
    """Train SASRec and save the model, settings and training history.

    Args:
        config: SASRec settings.
        data_config: Validated data configuration (gives the holdout dates).
        processed_dir: Folder with the sequences and manifests.
        output_dir: Folder for the artifacts.
        force: Train again even if artifacts already exist.

    Returns:
        Path of the saved weights.

    Raises:
        FileNotFoundError: If the sequences have not been built yet.
        RuntimeError: If existing artifacts were trained on different data or settings.
    """
    sequences_manifest_path = processed_dir / SEQUENCES_MANIFEST_FILE
    if not sequences_manifest_path.exists():
        raise FileNotFoundError("Sequences not found; run `python -m src.data.sequences` first")
    sequences_inputs = json.loads(sequences_manifest_path.read_text(encoding="utf-8"))["inputs"]
    mapping = json.loads((processed_dir / MAPPING_MANIFEST_FILE).read_text(encoding="utf-8"))

    holdout = data_config.periods["retrieval_holdout"]
    inputs = {
        "sequences": sequences_inputs,
        "holdout": [str(holdout.start), str(holdout.end)],
        "settings": asdict(config),
    }

    model_path, manifest_path = output_dir / MODEL_FILE, output_dir / MANIFEST_FILE
    if model_path.exists() and manifest_path.exists() and not force:
        if json.loads(manifest_path.read_text(encoding="utf-8"))["inputs"] != inputs:
            raise RuntimeError("Existing SASRec artifacts do not match the current data or settings; use --force")
        logger.info("Skip training: artifacts already exist (use --force to train again)")
        return model_path

    n_items = mapping["n_sasrec_items"]
    sequences = pd.read_parquet(processed_dir / SEQUENCES_FILE)
    train, cases = split_by_date(sequences, holdout)
    logger.info("Training on %s customers; early stopping on %s holdout cases", f"{len(train):,}", f"{len(cases):,}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)  # fixes the initial weights and the shuffling
    train_loader = DataLoader(NextItemDataset(train, config.max_len), batch_size=config.batch_size, shuffle=True)
    holdout_loader = DataLoader(HoldoutDataset(cases, n_items, config.max_len), batch_size=config.batch_size)
    model = SASRec(n_items, **config.model_kwargs).to(device)

    history, best_epoch = train_sasrec(
        model, train_loader, holdout_loader, device,
        max_epochs=config.max_epochs, patience=config.patience,
        learning_rate=config.learning_rate, monitor=config.monitor,
    )
    best_scores = evaluate_holdout(model, holdout_loader, device)

    # Write through temporary names so a crash never leaves a half-written file.
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_path = model_path.with_name(model_path.name + ".tmp")
    torch.save(model.state_dict(), temp_path)
    temp_path.replace(model_path)
    (output_dir / CONFIG_FILE).write_text(
        json.dumps({"n_items": n_items, "model": config.model_kwargs}, indent=2), encoding="utf-8"
    )
    (output_dir / HISTORY_FILE).write_text(json.dumps(history, indent=2), encoding="utf-8")
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": inputs,
        "torch_version": torch.__version__,
        "device": str(device),
        "n_training_customers": len(train),
        "n_holdout_cases": len(cases),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_holdout_scores": best_scores,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Saved model of epoch %d to %s", best_epoch, output_dir)
    return model_path

def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Train and save SASRec.")
    parser.add_argument("--force", action="store_true", help="train again even if artifacts exist")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train_and_save(load_sasrec_config(), load_data_config(), force=args.force)


if __name__ == "__main__":
    main()