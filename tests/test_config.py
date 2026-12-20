"""Tests for the choice of workspace folder.

The paths are fixed when ``src.config`` is first imported, so every case runs in
a new Python process with its own environment.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.config import PROJECT_ROOT

FOLDERS = ("CONFIGS_DIR", "DATA_DIR", "RAW_DIR", "PROCESSED_DIR", "ARTIFACTS_DIR", "REPORTS_DIR")
# Modules that write or read results: (module, name of a path or URI in it).
CONSUMERS = (
    ("src.evaluation.compare", "REPORTS_DIR"),
    ("src.tracking.log_evaluations", "REPORTS_DIR"),
    ("src.tracking.log_evaluations", "TRACKING_URI"),
    ("src.tracking.log_models", "TRACKING_URI"),
    ("src.tracking.log_models", "ARTIFACT_ROOT"),
)


def import_paths(workspace: str | None, code: str, cwd: Path) -> dict[str, str]:
    """Run code in a new interpreter and return the JSON it prints.

    Args:
        workspace: Value of HM_WORKSPACE, or None to leave it unset.
        code: Program that prints one JSON object.
        cwd: Folder to start in. Not the project root, so that "the current folder"
            and "the project" cannot be mistaken for each other.
    """
    env = {key: value for key, value in os.environ.items() if key != "HM_WORKSPACE"}
    env["PYTHONPATH"] = str(PROJECT_ROOT)  # find "src" from any folder
    if workspace is not None:
        env["HM_WORKSPACE"] = workspace
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True, check=True
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


def config_paths(workspace: str | None, cwd: Path) -> dict[str, str]:
    """Return every folder of src.config for one value of HM_WORKSPACE."""
    names = ("WORKSPACE", *FOLDERS)
    return import_paths(
        workspace, f"import json, src.config as c; print(json.dumps({{n: str(getattr(c, n)) for n in {names}}}))", cwd
    )


@pytest.mark.parametrize("unset", [None, ""])
def test_default_workspace_is_the_project(unset, tmp_path):
    paths = config_paths(unset, tmp_path)
    assert Path(paths["WORKSPACE"]) == PROJECT_ROOT
    assert Path(paths["RAW_DIR"]) == PROJECT_ROOT / "data" / "raw"


def test_every_folder_moves_with_the_workspace(tmp_path):
    paths = config_paths(str(tmp_path), tmp_path)
    for name in FOLDERS:
        assert Path(paths[name]).is_relative_to(tmp_path.resolve()), name


def test_relative_workspace_becomes_absolute(tmp_path):
    paths = config_paths("demo_workspace", tmp_path)
    assert Path(paths["WORKSPACE"]) == tmp_path.resolve() / "demo_workspace"


def test_no_module_writes_outside_the_workspace(tmp_path):
    """Guards against a module that builds its own path from PROJECT_ROOT."""
    code = "import json, importlib; print(json.dumps({" + ", ".join(
        f"'{module}.{name}': str(importlib.import_module('{module}').{name})" for module, name in CONSUMERS
    ) + "}))"
    workspace = tmp_path.resolve()

    for label, value in import_paths(str(workspace), code, workspace).items():
        inside = value.startswith(str(workspace)) or workspace.as_posix() in value
        assert inside, f"{label} points to {value}"