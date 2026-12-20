"""Build a complete demo system on synthetic data, with one command.

Creates a workspace folder, fills it with invented data and the project settings,
and runs the same pipeline steps as for the real data, each in its own process
with ``HM_WORKSPACE`` pointing at that folder. No demo-specific copy of the
pipeline exists, and the real ``data/`` and ``artifacts/`` are never touched.

Every build starts from nothing: what an earlier build left in the workspace is
removed, so a changed generator or setting can never be mixed with old outputs.

Usage (from the project root):
    python -m src.demo.build
    python -m src.demo.build --workspace <folder>
"""

import argparse
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from src.config import PROJECT_ROOT
from src.demo.synthetic import MARKER, generate

logger = logging.getLogger(__name__)

DEFAULT_WORKSPACE = PROJECT_ROOT / "demo_workspace"
# All that a build owns. "data" is last: it holds the marker that allows a rebuild.
BUILT_FOLDERS = ("artifacts", "reports", "configs", "data")
# The real settings ask for 20,000 sampled customers; the demo shop has 5,000 in total.
DEMO_SAMPLE_SIZE = 3000
STEPS = (
    "src.data.ingestion",
    "src.data.sampling",
    "src.data.temporal_split",
    "src.data.mappings",
    "src.data.sequences",
    "src.data.graph",
    "src.data.features",
    "src.models.train_sasrec",
    "src.models.train_graphsage",
    "src.ranking.train_ranker",
    "src.serving.recommender",  # prepares the serving table and answers a few requests
)


def prepare_workspace(workspace: Path, seed: int = 42) -> None:
    """Create a clean workspace with synthetic raw data and demo settings.

    Args:
        workspace: Folder to build in. It must be new, empty, or an earlier demo
            workspace (recognised by the marker of the synthetic data).
        seed: Seed of the synthetic data.

    Raises:
        ValueError: If the folder is the project itself or holds something else.
    """
    workspace = workspace.resolve()
    if workspace == PROJECT_ROOT:
        raise ValueError("the demo cannot be built in the project folder: it holds the real data and settings")
    raw_dir = workspace / "data" / "raw"
    # Empty folders hold nothing to lose, so only files count as "something else".
    has_files = any(path.is_file() for path in workspace.rglob("*"))
    if has_files and not (raw_dir / MARKER).exists():
        raise ValueError(f"{workspace} holds files and is not a demo workspace; choose another folder")

    # Delete files but keep folders: OneDrive marks folders read-only, and Windows
    # then refuses to remove them.
    for name in BUILT_FOLDERS:
        for path in (workspace / name).rglob("*"):
            if path.is_file():
                path.unlink()
    generate(raw_dir, seed=seed)

    shutil.copytree(PROJECT_ROOT / "configs", workspace / "configs", dirs_exist_ok=True)
    data_config = workspace / "configs" / "data.yaml"
    settings = yaml.safe_load(data_config.read_text(encoding="utf-8"))
    settings["sampling"]["n_customers"] = DEMO_SAMPLE_SIZE
    data_config.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")


def run_steps(workspace: Path) -> None:
    """Run every pipeline step against the workspace.

    Args:
        workspace: A folder made by :func:`prepare_workspace`.

    Raises:
        subprocess.CalledProcessError: If a step fails; later steps are not run.
    """
    env = {**os.environ, "HM_WORKSPACE": str(workspace.resolve())}
    for number, module in enumerate(STEPS, start=1):
        logger.info("Step %d/%d: %s", number, len(STEPS), module)
        start = time.perf_counter()
        subprocess.run([sys.executable, "-m", module], cwd=PROJECT_ROOT, env=env, check=True)
        logger.info("Step %d/%d finished in %.0f s", number, len(STEPS), time.perf_counter() - start)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Build the demo system on synthetic data.")
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE, help="folder to build in")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prepare_workspace(args.workspace, args.seed)
    run_steps(args.workspace)
    logger.info("Demo ready. To serve it, set HM_WORKSPACE=%s and start src.serving.api", args.workspace.resolve())


if __name__ == "__main__":
    main()