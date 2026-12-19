"""Train XGBRanker on the ranking table and order candidates with it.

The ranker learns, inside each query, to put bought articles above the others. It
only compares rows of the same query, so the queries must lie together (``qid``).

Input:  DataFrames of the table ``ranking_rows``.
Output: a fitted model, and ranked article lists per query.
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from src.ranking.dataset import FEATURE_COLUMNS


def to_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Feature matrix in the fixed column order; missing values become NaN.

    Args:
        frame: Rows of the ranking table.

    Returns:
        Array of shape (rows, len(FEATURE_COLUMNS)).
    """
    return frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32, na_value=np.nan)


def train_ranker(
    frame: pd.DataFrame, validation_share: float = 0.2, seed: int = 42, **params
) -> tuple[xgb.XGBRanker, dict]:
    """Fit the ranker, stopping early on queries that were set aside.

    Queries without any bought candidate are dropped: they say nothing about order.

    Args:
        frame: Ranking table with ``label``.
        validation_share: Share of the queries used only to decide when to stop.
        seed: Seed of the query split and of the model.
        **params: Overrides of the XGBoost settings.

    Returns:
        The fitted model and a summary (query and row counts, best number of trees,
        validation NDCG@10).

    Raises:
        ValueError: If there are not at least two queries with a bought candidate.
    """
    useful = frame.groupby("query_id")["label"].transform("max") > 0
    data = frame[useful].sort_values(["query_id", "article_id"], ignore_index=True)
    query_ids = data["query_id"].unique()  # sorted, because the rows are
    if len(query_ids) < 2:
        raise ValueError("training needs at least two queries with a bought candidate")
    n_validation = max(1, int(len(query_ids) * validation_share))
    held_out = np.random.default_rng(seed).choice(query_ids, size=n_validation, replace=False)
    is_validation = data["query_id"].isin(held_out).to_numpy()
    qid = pd.factorize(data["query_id"])[0]  # non-decreasing, as XGBoost requires

    settings = {
        "objective": "rank:ndcg", "eval_metric": "ndcg@10", "n_estimators": 1000, "learning_rate": 0.05,
        "max_depth": 6, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8,
        "early_stopping_rounds": 200, "random_state": seed, "tree_method": "hist", **params,
    }
    matrix, labels = to_matrix(data), data["label"].to_numpy()
    model = xgb.XGBRanker(**settings)
    model.fit(
        matrix[~is_validation], labels[~is_validation], qid=qid[~is_validation],
        eval_set=[(matrix[is_validation], labels[is_validation])], eval_qid=[qid[is_validation]],
        verbose=False,
    )
    summary = {
        "train_queries": int(len(query_ids) - n_validation),
        "validation_queries": int(n_validation),
        "train_rows": int((~is_validation).sum()),
        "best_trees": int(model.best_iteration + 1),
        "validation_ndcg@10": float(model.best_score),
    }
    return model, summary


def rank_with_model(model: xgb.XGBRanker, frame: pd.DataFrame, k: int = 10) -> dict[str, list[str]]:
    """Order the candidates of every query by the model score.

    Args:
        model: Fitted ranker.
        frame: Ranking table (``label`` not needed).
        k: Length of each list.

    Returns:
        Query ID to article IDs, best first; equal scores are ordered by article_id.
    """
    scored = frame[["query_id", "article_id"]].copy()
    scored["score"] = model.predict(to_matrix(frame))
    scored = scored.sort_values(["query_id", "score", "article_id"], ascending=[True, False, True])
    top = scored.groupby("query_id", sort=False).head(k)
    return {query_id: list(group) for query_id, group in top.groupby("query_id", sort=False)["article_id"]}