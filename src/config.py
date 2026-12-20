"""Central project paths.

Every module and notebook imports paths from here, so the folder layout is
defined in exactly one place.

There are two roots. PROJECT_ROOT is where the code is. WORKSPACE is where one
run of the system keeps its settings, data, models and reports. They are the
same folder unless the environment variable ``HM_WORKSPACE`` names another one,
which is how demo mode runs the same code without touching the real data.
"""

import os
from pathlib import Path

# This file lives in <project root>/src/, so the root is one level above "src".
# Deriving it from __file__ avoids hardcoding any machine-specific path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Read once, at import: set the variable before starting Python. An empty value
# counts as not set, so it can never mean "the current folder" by accident.
WORKSPACE = Path(os.environ.get("HM_WORKSPACE") or PROJECT_ROOT).resolve()

CONFIGS_DIR = WORKSPACE / "configs"  # YAML settings (versioned in the project root)
DATA_DIR = WORKSPACE / "data"
RAW_DIR = DATA_DIR / "raw"              # Bronze: original CSV files, never modified
PROCESSED_DIR = DATA_DIR / "processed"  # Silver: typed Parquet copies of the raw files
ARTIFACTS_DIR = WORKSPACE / "artifacts"  # trained models, indexes, experiment outputs (never committed)
REPORTS_DIR = WORKSPACE / "reports"      # evaluation results (aggregates only)