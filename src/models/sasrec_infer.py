"""Use a trained SASRec to recommend items for any customer at any cutoff date.

SASRec reads item sequences, not customer IDs, so it can serve customers that were
not in the training sample, as long as they bought at least one known (warm) item
before the cutoff. Customers without such a purchase get no list here; the caller
falls back to the popularity list.

Input:  a DuckDB connection with the views ``transactions`` and ``sasrec_items``
        (columns ``article_id``, ``sasrec_idx``), and a trained model.
Output: ranked lists of SASRec item numbers (map them back with ``sasrec_items``).
"""

from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd
import torch

from src.models.sasrec import SASRec
from src.models.sasrec_data import pad_left

def build_query_histories(
    con: duckdb.DuckDBPyConnection, customer_ids: list[str], cutoff: date, max_len: int
) -> dict[str, np.ndarray]:
    """Collect each customer's warm-item sequence from purchases before the cutoff.

    Same rules as the training sequences: oldest first, items bought on the same day
    ordered by article_id, same-day copies merged. Unlike training, the window is not
    limited to Period A: everything before the cutoff counts, and only the newest
    ``max_len`` items are kept.

    Args:
        con: Connection with the views ``transactions`` and ``sasrec_items``.
        customer_ids: Customers to build a history for.
        cutoff: First day that must NOT be used.
        max_len: Number of newest items to keep.

    Returns:
        Customer ID to item numbers. Customers without any warm purchase are absent.
    """
    con.register("query_customers", pd.DataFrame({"customer_id": customer_ids}))
    try:
        frame = con.execute(f"""
            WITH purchases AS (
                SELECT DISTINCT t.customer_id, t.t_dat, t.article_id, s.sasrec_idx
                FROM transactions t
                JOIN query_customers q ON t.customer_id = q.customer_id
                JOIN sasrec_items s ON t.article_id = s.article_id
                WHERE t.t_dat < DATE '{cutoff}'
            )
            SELECT customer_id, list(sasrec_idx ORDER BY t_dat, article_id) AS items
            FROM purchases
            GROUP BY customer_id
        """).df()
    finally:
        con.unregister("query_customers")
    return {row.customer_id: np.asarray(row.items[-max_len:], dtype=np.int64) for row in frame.itertuples()}

def catalog_mask(
    con: duckdb.DuckDBPyConnection, cutoff: date, lookback_weeks: int, n_items: int
) -> np.ndarray:
    """Mark the items that were on sale shortly before the cutoff.

    Args:
        con: Connection with the views ``transactions`` and ``sasrec_items``.
        cutoff: First day that must NOT be used.
        lookback_weeks: An item counts as available if it sold in this many weeks before the cutoff.
        n_items: Number of SASRec items.

    Returns:
        Boolean array of length ``n_items + 1``; index 0 (padding) is always False.
    """
    start = cutoff - timedelta(weeks=lookback_weeks)
    sold = con.execute(f"""
        SELECT DISTINCT s.sasrec_idx
        FROM transactions t JOIN sasrec_items s ON t.article_id = s.article_id
        WHERE t.t_dat >= DATE '{start}' AND t.t_dat < DATE '{cutoff}'
    """).df()["sasrec_idx"].to_numpy()
    mask = np.zeros(n_items + 1, dtype=bool)
    mask[sold] = True
    return mask

@torch.no_grad()
def recommend(
    model: SASRec,
    histories: dict[str, np.ndarray],
    allowed: np.ndarray,
    device: torch.device,
    k: int = 20,
    batch_size: int = 512,
) -> dict[str, list[int]]:
    """Rank the allowed items for every customer that has a history.

    Items the customer already bought stay eligible, because repurchases are common.

    Args:
        model: Trained model (put into evaluation mode here).
        histories: Output of :func:`build_query_histories`.
        allowed: Output of :func:`catalog_mask`; only items marked True can be recommended.
        device: Device the model lives on.
        k: Length of each list.
        batch_size: Customers scored at once.

    Returns:
        Customer ID to the K best item numbers, best first.
    """
    model.eval()
    max_len = model.position_embedding.num_embeddings
    blocked = torch.from_numpy(~allowed).to(device)  # True = may not be recommended
    customers = [c for c, items in histories.items() if len(items) > 0]
    result: dict[str, list[int]] = {}
    for start in range(0, len(customers), batch_size):
        chunk = customers[start:start + batch_size]
        batch = torch.from_numpy(np.stack([pad_left(histories[c], max_len) for c in chunk])).to(device)
        scores = model.score_items(model(batch)[:, -1])
        scores[:, blocked] = -torch.inf
        for customer, top in zip(chunk, scores.topk(k, dim=1).indices.cpu().tolist()):
            result[customer] = top
    return result

@torch.no_grad()
def encode_histories(
    model: SASRec, histories: dict[str, np.ndarray], device: torch.device, batch_size: int = 512
) -> tuple[list[str], np.ndarray]:
    """Turn each customer's history into one query vector.

    The vector is the model output at the newest item; its dot product with an item
    embedding is the score that :func:`recommend` ranks by.

    Args:
        model: Trained model (put into evaluation mode here).
        histories: Output of :func:`build_query_histories`.
        device: Device the model lives on.
        batch_size: Customers encoded at once.

    Returns:
        Customer IDs and their vectors, shape (n_customers, dim), in the same order.
    """
    model.eval()
    max_len = model.position_embedding.num_embeddings
    customers = [c for c, items in histories.items() if len(items) > 0]
    vectors = []
    for start in range(0, len(customers), batch_size):
        chunk = customers[start:start + batch_size]
        batch = torch.from_numpy(np.stack([pad_left(histories[c], max_len) for c in chunk])).to(device)
        vectors.append(model(batch)[:, -1].cpu().numpy())
    return customers, np.concatenate(vectors)