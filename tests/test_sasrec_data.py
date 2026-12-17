"""Tests for the SASRec data preparation, on a few hand-made sequences.

The data puts purchases exactly on the holdout boundaries (the day before it
and its first day), where leakage into the training data would happen.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.data.settings import DateRange
from src.models.sasrec_data import HoldoutDataset, NextItemDataset, make_training_pair, pad_left, split_by_date

HOLDOUT = DateRange(start=date(2020, 8, 26), end=date(2020, 9, 2))


def make_sequences(rows: list[tuple[list[int], list[str]]]) -> pd.DataFrame:
    """Build a sequences table from (items, dates) pairs."""
    return pd.DataFrame(
        {
            "customer_idx": range(len(rows)),
            "item_sequence": [np.array(items) for items, _ in rows],
            "date_sequence": [pd.to_datetime(dates).to_numpy() for _, dates in rows],
        }
    )


# Customer 0: two items before the holdout, then buys item 3 on 08-27 and item 4 on 08-30.
# Customer 1: one item before, then buys items 6 and 7 on 08-27 (first day) and 8 on 08-28.
# Customer 2: no purchase in the holdout.
# Customer 3: first ever purchase inside the holdout.
# Customer 4: item 13 is bought on 08-26, the very first day of the holdout.
SEQUENCES = make_sequences(
    [
        ([1, 2, 3, 4], ["2020-08-01", "2020-08-10", "2020-08-27", "2020-08-30"]),
        ([5, 6, 7, 8], ["2020-08-01", "2020-08-27", "2020-08-27", "2020-08-28"]),
        ([9, 10], ["2020-08-01", "2020-08-02"]),
        ([11], ["2020-08-30"]),
        ([12, 13], ["2020-08-25", "2020-08-26"]),
    ]
)

def test_pad_left_pads_short_and_keeps_the_newest_of_long_sequences():
    assert pad_left(np.array([7, 8]), 4).tolist() == [0, 0, 7, 8]
    assert pad_left(np.array([1, 2, 3, 4, 5]), 3).tolist() == [3, 4, 5]
    assert pad_left(np.array([1, 2, 3]), 3).tolist() == [1, 2, 3]


def test_training_pair_is_shifted_by_one_position():
    inputs, targets = make_training_pair(np.array([11, 22, 33, 44]), max_len=6)
    assert inputs.tolist() == [0, 0, 0, 11, 22, 33]
    assert targets.tolist() == [0, 0, 0, 22, 33, 44]


def test_training_pair_of_a_long_sequence_uses_the_newest_items():
    inputs, targets = make_training_pair(np.arange(1, 11), max_len=3)
    assert inputs.tolist() == [7, 8, 9]
    assert targets.tolist() == [8, 9, 10]

def test_split_puts_only_items_before_the_holdout_into_training():
    train, _ = split_by_date(SEQUENCES, HOLDOUT)
    # Customers 0 and 2 have at least two items before 08-26; the others do not.
    assert [t.tolist() for t in train] == [[1, 2], [9, 10]]


def test_split_builds_the_holdout_cases_like_the_real_queries():
    _, cases = split_by_date(SEQUENCES, HOLDOUT)
    assert [(h.tolist(), t.tolist()) for h, t in cases] == [
        ([1, 2], [3]),     # only the first shopping day counts (not item 4)
        ([5], [6, 7]),     # two items on the first day, item 8 is a later day
        ([12], [13]),      # a purchase on the first day of the holdout is a target
    ]
    # Customer 3 has no history, so there is nothing to predict from.


def test_changing_the_holdout_does_not_change_the_training_data():
    changed = make_sequences(
        [
            ([1, 2, 99, 98], ["2020-08-01", "2020-08-10", "2020-08-27", "2020-08-30"]),
            ([5, 97, 96, 95], ["2020-08-01", "2020-08-27", "2020-08-27", "2020-08-28"]),
            ([9, 10], ["2020-08-01", "2020-08-02"]),
            ([94], ["2020-08-30"]),
            ([12, 93], ["2020-08-25", "2020-08-26"]),
        ]
    )
    original_train, _ = split_by_date(SEQUENCES, HOLDOUT)
    changed_train, _ = split_by_date(changed, HOLDOUT)
    assert [t.tolist() for t in changed_train] == [t.tolist() for t in original_train]

def test_datasets_yield_tensors_of_the_expected_shape():
    train, cases = split_by_date(SEQUENCES, HOLDOUT)
    inputs, targets = NextItemDataset(train, max_len=4)[0]
    assert inputs.tolist() == [0, 0, 0, 1]
    assert targets.tolist() == [0, 0, 0, 2]

    history, answer = HoldoutDataset(cases, n_items=13, max_len=4)[1]
    assert history.tolist() == [0, 0, 0, 5]
    assert answer.shape == (14,)  # item numbers 1..13 plus the padding position 0
    assert answer.nonzero().flatten().tolist() == [6, 7]

    