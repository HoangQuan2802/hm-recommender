"""Ranking metrics for one recommendation list.

Every function scores a single query: a ranked list of recommended article IDs
against the set of articles the customer actually bought (the targets).
Averaging over many queries is done in ``src/evaluation/evaluate.py``.

Conventions:
    * Relevance is binary: an article is either in the target set or not.
    * Recall divides by the size of the FULL target set, so targets that no
      model could retrieve still count against the score.
    * A list shorter than K is allowed; missing positions simply score nothing.
    * Duplicated IDs in a recommendation list are an error, because a repeated
      hit would be counted twice and inflate the score.
"""

import math
from collections.abc import Sequence


def _check_inputs(recommended: Sequence[str], relevant: set[str], k: int) -> list[str]:
    """Validate the inputs and cut the list to the top K.

    Args:
        recommended: Ranked article IDs, best first.
        relevant: Target article IDs.
        k: Cut-off rank.

    Returns:
        The first K recommended IDs.

    Raises:
        ValueError: If K is not positive, the target set is empty, or the list has duplicates.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant:
        raise ValueError("A query must have at least one relevant article")
    if len(set(recommended)) != len(recommended):
        raise ValueError("Recommendation list contains duplicated articles")
    return list(recommended[:k])


def hit_rate_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """Return 1.0 if at least one relevant article is in the top K, else 0.0.

    Args:
        recommended: Ranked article IDs, best first.
        relevant: Target article IDs.
        k: Cut-off rank.

    Returns:
        0.0 or 1.0.
    """
    top = _check_inputs(recommended, relevant, k)
    return float(any(item in relevant for item in top))


def recall_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the relevant articles found in the top K.

    Args:
        recommended: Ranked article IDs, best first.
        relevant: Target article IDs.
        k: Cut-off rank.

    Returns:
        ``hits in top K / number of relevant articles``.
    """
    top = _check_inputs(recommended, relevant, k)
    hits = sum(item in relevant for item in top)
    return hits / len(relevant)


def mrr_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """Reciprocal rank of the first relevant article in the top K.

    Args:
        recommended: Ranked article IDs, best first.
        relevant: Target article IDs.
        k: Cut-off rank.

    Returns:
        ``1 / rank`` of the first hit, or 0.0 if there is none.
    """
    top = _check_inputs(recommended, relevant, k)
    for position, item in enumerate(top, start=1):
        if item in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """Normalized discounted cumulative gain with binary relevance.

    A hit at position ``i`` (1-based) earns ``1 / log2(i + 1)``. The sum is divided
    by the best possible sum, which puts all relevant articles at the top.

    Args:
        recommended: Ranked article IDs, best first.
        relevant: Target article IDs.
        k: Cut-off rank.

    Returns:
        A value between 0.0 and 1.0.
    """
    top = _check_inputs(recommended, relevant, k)
    dcg = sum(1.0 / math.log2(position + 1) for position, item in enumerate(top, start=1) if item in relevant)
    ideal = sum(1.0 / math.log2(position + 1) for position in range(1, min(len(relevant), k) + 1))
    return dcg / ideal