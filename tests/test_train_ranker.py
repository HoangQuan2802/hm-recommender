"""Tests for the guards around ranker training: settings, stale artifacts, save and load.

Building the real week-B table needs the data and both neural models, so it is
replaced by a small synthetic table. These tests run anywhere, including CI.
"""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.data.settings import load_data_config
from src.ranking import train_ranker
from src.ranking.dataset import FEATURE_COLUMNS
from src.ranking.ranker import rank_with_model

CONFIG = train_ranker.RankerConfig(
    seed=1, n_queries=100, depth=10, validation_share=0.2, n_estimators=10, learning_rate=0.3,
    max_depth=3, min_child_weight=1, subsample=1.0, colsample_bytree=1.0, early_stopping_rounds=5,
)


def synthetic_table(n_queries: int = 30, n_candidates: int = 6) -> pd.DataFrame:
    """In every query the bought article has the largest ``sales_1w``."""
    rng = np.random.default_rng(0)
    rows = []
    for q in range(n_queries):
        for a, sales in enumerate(rng.permutation(n_candidates)):
            row = {name: np.nan for name in FEATURE_COLUMNS}
            row.update(query_id=f"q{q:02d}", article_id=f"a{a}", sales_1w=sales, label=int(sales == n_candidates - 1))
            rows.append(row)
    return pd.DataFrame(rows)

@pytest.fixture
def project(tmp_path, monkeypatch):
    """A tiny project folder; the table building is faked and its calls are counted."""
    processed, artifacts = tmp_path / "processed", tmp_path / "artifacts"
    processed.mkdir()
    for name in ("sasrec", "graphsage"):
        (artifacts / name).mkdir(parents=True)
        (artifacts / name / "model.pt").write_bytes(name.encode())
    manifest = {"settings": {"v": 1}, "sample_fingerprint_sha256": "abc"}
    (processed / "queries_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    pd.DataFrame({"query_id": ["q00"], "customer_id": ["c0"], "period": ["ranker"]}).to_parquet(processed / "queries.parquet")
    pd.DataFrame({"query_id": ["q00"], "article_id": ["a0"]}).to_parquet(processed / "query_targets.parquet")

    calls = []

    def fake_build(con, *args, **kwargs):
        calls.append(1)
        con.register("synthetic", synthetic_table())
        con.execute("CREATE TABLE ranking_rows AS SELECT * FROM synthetic")

    monkeypatch.setattr(train_ranker, "ARTIFACTS_DIR", artifacts)
    monkeypatch.setattr(train_ranker, "build_period_table", fake_build)

    def run(config=CONFIG, **kwargs):
        return train_ranker.train_and_save(config, load_data_config(), processed, artifacts / "ranker", **kwargs)

    return run, artifacts, calls

def test_the_project_settings_file_is_valid():
    assert train_ranker.load_ranker_config().early_stopping_rounds == 200


@pytest.mark.parametrize("change", [{"validation_share": 2}, {"max_depth": 0}, {"subsample": 0}])
def test_impossible_settings_are_rejected(change):
    with pytest.raises(ValueError):
        replace(CONFIG, **change)


def test_missing_retrieval_model_is_reported(project):
    run, artifacts, _ = project
    (artifacts / "sasrec" / "model.pt").unlink()
    with pytest.raises(FileNotFoundError):
        run()


def test_saved_ranker_loads_and_ranks(project):
    run, artifacts, _ = project
    run()
    model = train_ranker.load_ranker(artifacts / "ranker")
    ranked = rank_with_model(model, synthetic_table(), k=1)
    bought = synthetic_table().query("label == 1").set_index("query_id")["article_id"]
    assert all(ranked[query] == [article] for query, article in bought.items())


def test_training_is_skipped_until_forced(project):
    run, _, calls = project
    run()
    run()
    assert len(calls) == 1
    run(force=True)
    assert len(calls) == 2


def test_a_changed_retrieval_model_or_setting_is_refused(project):
    run, artifacts, _ = project
    run()
    with pytest.raises(RuntimeError):
        run(replace(CONFIG, learning_rate=0.1))
    (artifacts / "graphsage" / "model.pt").write_bytes(b"retrained")
    with pytest.raises(RuntimeError):
        run()


def test_a_ranker_with_other_features_is_not_loaded(project):
    run, artifacts, _ = project
    run()
    path = artifacts / "ranker" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["inputs"]["features"] = manifest["inputs"]["features"][::-1]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError):
        train_ranker.load_ranker(artifacts / "ranker")