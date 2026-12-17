"""Prepare purchase sequences for SASRec training and early stopping.

Input:  the sequences table (customer_idx, item_sequence, date_sequence) of Period A.
Output: PyTorch datasets that yield fixed-length tensors.

Conventions:
    * Item numbers come from the SASRec mapping: 1..n_items, and 0 means padding.
    * Sequences are padded on the left, so the newest item is always the last position.
    * The last week of Period A (the holdout) is never used for learning; it is
      only used to decide when to stop training.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.settings import DateRange

PAD = 0
MAX_LEN = 50

def pad_left(items: np.ndarray, length: int) -> np.ndarray:
    """Cut a sequence to its newest ``length`` items and pad it with zeros on the left.

    Args:
        items: Item numbers, oldest first.
        length: Wanted length.

    Returns:
        Array of shape (length,).
    """
    items = np.asarray(items, dtype=np.int64)[-length:]
    padded = np.full(length, PAD, dtype=np.int64)
    padded[length - len(items):] = items
    return padded


def make_training_pair(items: np.ndarray, max_len: int = MAX_LEN) -> tuple[np.ndarray, np.ndarray]:
    """Turn one sequence into an input and a target shifted by one position.

    At every position the target is the item bought next. Only the newest
    ``max_len + 1`` items are used (one extra, because of the shift).

    Args:
        items: Item numbers, oldest first, at least two items.
        max_len: Model input length.

    Returns:
        Padded input and padded target, both of shape (max_len,).
    """
    items = np.asarray(items, dtype=np.int64)[-(max_len + 1):]
    return pad_left(items[:-1], max_len), pad_left(items[1:], max_len)

def split_by_date(
    sequences: pd.DataFrame, holdout: DateRange
) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """Separate learning data from the early-stopping holdout.

    Args:
        sequences: Table with ``item_sequence`` and ``date_sequence`` (dates in ascending order).
        holdout: Date range of the holdout week.

    Returns:
        ``train``: for each customer with at least 2 items before the holdout, those items.
        ``cases``: for each customer with history before the holdout who buys inside it,
        a pair (history before the holdout, distinct items bought on the first
        shopping day inside the holdout). This mirrors how the real queries are defined.
    """
    start, end = np.datetime64(holdout.start), np.datetime64(holdout.end)
    train, cases = [], []
    for items, dates in zip(sequences["item_sequence"], sequences["date_sequence"]):
        items = np.asarray(items, dtype=np.int64)
        dates = np.asarray(dates, dtype="datetime64[D]")
        before = dates < start
        inside = (dates >= start) & (dates < end)
        if before.sum() >= 2:
            train.append(items[before])
        if before.any() and inside.any():
            first_day = dates[inside].min()
            cases.append((items[before], items[dates == first_day]))
    return train, cases


class NextItemDataset(Dataset):
    """Training examples: for every customer, a padded input and its shifted target."""

    def __init__(self, sequences: list[np.ndarray], max_len: int = MAX_LEN) -> None:
        """Store the sequences.

        Args:
            sequences: Output ``train`` of :func:`split_by_date`.
            max_len: Model input length.
        """
        self.sequences = sequences
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, targets = make_training_pair(self.sequences[index], self.max_len)
        return torch.from_numpy(inputs), torch.from_numpy(targets)


class HoldoutDataset(Dataset):
    """Early-stopping examples: a padded history and the set of items bought next."""

    def __init__(self, cases: list[tuple[np.ndarray, np.ndarray]], n_items: int, max_len: int = MAX_LEN) -> None:
        """Store the cases.

        Args:
            cases: Output ``cases`` of :func:`split_by_date`.
            n_items: Number of SASRec items (numbers 1..n_items).
            max_len: Model input length.
        """
        self.cases = cases
        self.n_items = n_items
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        history, targets = self.cases[index]
        # One 0/1 value per item number (position 0 = padding stays 0): easy to batch.
        answer = torch.zeros(self.n_items + 1)
        answer[torch.from_numpy(targets)] = 1.0
        return torch.from_numpy(pad_left(history, self.max_len)), answer

