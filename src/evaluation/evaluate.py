"""Score recommendation lists on the evaluation queries.

The same functions score every model (popularity, SASRec, GraphSAGE, rank
fusion, XGBRanker), which keeps the comparison fair.

Typical use:
    targets = targets_by_query(pd.read_parquet("data/processed/query_targets.parquet"))
    scores = score_queries({"validation_C123": ["0108775015", ...]}, targets, ks=(10, 20))
    summarize(scores, queries, by=["period", "cohort"])
"""

from collections.abc import Mapping, Sequence

import pandas as pd

from src.evaluation.metrics import hit_rate_at_k, mrr_at_k, ndcg_at_k, recall_at_k

METRICS = {
    "recall": recall_at_k,
    "ndcg": ndcg_at_k,
    "hit_rate": hit_rate_at_k,
    "mrr": mrr_at_k,
}


def targets_by_query(targets: pd.DataFrame) -> dict[str, set[str]]:
    """Group the long target table into one set of articles per query.

    Args:
        targets: Table with ``query_id`` and ``article_id`` columns.

    Returns:
        Mapping from query ID to the set of target article IDs.
    """
    return {query_id: set(group) for query_id, group in targets.groupby("query_id")["article_id"]}


def score_queries(
    rankings: Mapping[str, Sequence[str]],
    targets: Mapping[str, set[str]],
    ks: Sequence[int] = (10, 20),
) -> pd.DataFrame:
    """Compute every metric for every ranked query.

    A query with an empty list is kept and scores zero: queries a model cannot
    answer must count against it, never disappear from the average.

    Args:
        rankings: Query ID to ranked article IDs (best first).
        targets: Query ID to the set of relevant article IDs.
        ks: Cut-off ranks.

    Returns:
        One row per query with columns such as ``recall@10`` and ``ndcg@10``.

    Raises:
        KeyError: If a ranked query has no targets.
    """
    rows = []
    for query_id, recommended in rankings.items():
        relevant = targets[query_id]
        row = {"query_id": query_id, "n_recommended": len(recommended)}
        for k in ks:
            for name, metric in METRICS.items():
                row[f"{name}@{k}"] = metric(recommended, relevant, k)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(scores: pd.DataFrame, queries: pd.DataFrame, by: Sequence[str] = ("period", "cohort")) -> pd.DataFrame:
    """Average the per-query scores over groups of queries.

    Args:
        scores: Output of :func:`score_queries`.
        queries: Query table with ``query_id`` and the grouping columns.
        by: Columns to group by, for example ``["period", "cohort"]``.

    Returns:
        One row per group with the number of queries and the mean of every metric.
    """
    by = list(by)
    merged = scores.merge(queries[["query_id", *by]], on="query_id", how="left", validate="one_to_one")
    metric_columns = [c for c in scores.columns if "@" in c]
    summary = merged.groupby(by)[metric_columns].mean()
    summary.insert(0, "n_queries", merged.groupby(by).size())
    return summary.reset_index()