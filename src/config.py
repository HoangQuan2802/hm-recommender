"""Central project paths.

Every module and notebook imports paths from here, so the folder layout is
defined in exactly one place.
"""

from pathlib import Path

# This file lives in <project root>/src/, so the root is one level above "src".
# Deriving it from __file__ avoids hardcoding any machine-specific path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = PROJECT_ROOT / "configs"  # versioned YAML settings

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # Bronze: original CSV files, never modified
PROCESSED_DIR = DATA_DIR / "processed"  # Silver: typed Parquet copies of the raw files
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"  # trained models, indexes, experiment outputs (never committed)