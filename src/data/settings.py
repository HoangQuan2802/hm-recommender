"""Typed access to the data configuration in ``configs/data.yaml``.

The temporal split, sampling rules and cold-start definitions live in one YAML
file. This module loads it into immutable objects and checks that the periods
are consistent, so a mistake in the dates fails immediately instead of silently
leaking future data into training.

Usage:
    from src.data.settings import load_data_config

    config = load_data_config()
    config.periods["test"].sql_filter("t_dat")
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

from src.config import CONFIGS_DIR

DATA_CONFIG_PATH = CONFIGS_DIR / "data.yaml"

# Periods that must be present, in chronological order of use.
REQUIRED_PERIODS = ("retrieval_train", "retrieval_holdout", "ranker", "validation", "test")


@dataclass(frozen=True)
class DateRange:
    """A half-open range of days: ``start`` is included, ``end`` is excluded.

    Attributes:
        start: First day of the range.
        end: First day after the range.
    """

    start: date
    end: date

    def __post_init__(self) -> None:
        """Reject empty or reversed ranges."""
        if self.start >= self.end:
            raise ValueError(f"Invalid range: start {self.start} must be before end {self.end}")

    def sql_filter(self, column: str = "t_dat") -> str:
        """Build a SQL condition that keeps only the days inside the range.

        Args:
            column: Name of the date column.

        Returns:
            A condition such as ``t_dat >= DATE '2020-09-02' AND t_dat < DATE '2020-09-09'``.
        """
        return f"{column} >= DATE '{self.start}' AND {column} < DATE '{self.end}'"


@dataclass(frozen=True)
class DataConfig:
    """All data settings, validated.

    Attributes:
        seed: Random seed for reproducible sampling.
        n_customers: Number of customers in the training sample.
        min_shopping_days: Minimum distinct shopping days to be eligible for the sample.
        history_start: First day of the history window.
        periods: Date range of every named period.
        warm_min_purchases: Purchases needed for an article to be warm.
        catalog_lookback_weeks: Weeks of sales that make an article recommendable.
        few_shot_max_days: Maximum shopping days of a few-shot customer.
    """

    seed: int
    n_customers: int
    min_shopping_days: int
    history_start: date
    periods: dict[str, DateRange]
    warm_min_purchases: int
    catalog_lookback_weeks: int
    few_shot_max_days: int

    def __post_init__(self) -> None:
        """Check that the periods form a leak-free chronological sequence."""
        missing = set(REQUIRED_PERIODS) - set(self.periods)
        if missing:
            raise ValueError(f"Missing periods: {sorted(missing)}")

        train = self.periods["retrieval_train"]
        holdout = self.periods["retrieval_holdout"]
        ranker = self.periods["ranker"]
        validation = self.periods["validation"]
        test = self.periods["test"]

        # The sampling history must be exactly Period A, otherwise eligibility
        # would use days that the retrieval models never see.
        if self.history_start != train.start:
            raise ValueError("sampling.history_start must equal retrieval_train.start")
        # Periods A, B, C, D must follow each other with no gap and no overlap.
        if not (train.end == ranker.start and ranker.end == validation.start and validation.end == test.start):
            raise ValueError("Periods must be contiguous: A -> B -> C -> D")
        # The early-stopping holdout is the tail of Period A, so it can never touch Period B.
        if not (train.start <= holdout.start and holdout.end == train.end):
            raise ValueError("retrieval_holdout must be the final part of retrieval_train")

    @property
    def train_cutoff(self) -> date:
        """First day the retrieval models must not see (start of Period B)."""
        return self.periods["ranker"].start


def _parse_date(value: object) -> date:
    """Convert a YAML value to a date.

    Args:
        value: A date object or an ISO string such as ``"2020-09-02"``.

    Returns:
        The parsed date.
    """
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def load_data_config(path: Path = DATA_CONFIG_PATH) -> DataConfig:
    """Load and validate the data configuration.

    Args:
        path: Location of the YAML file.

    Returns:
        The validated configuration.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a period is missing or the periods are inconsistent.
    """
    with open(path, encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    periods = {
        name: DateRange(_parse_date(bounds["start"]), _parse_date(bounds["end"]))
        for name, bounds in raw["periods"].items()
    }
    return DataConfig(
        seed=raw["seed"],
        n_customers=raw["sampling"]["n_customers"],
        min_shopping_days=raw["sampling"]["min_shopping_days"],
        history_start=_parse_date(raw["sampling"]["history_start"]),
        periods=periods,
        warm_min_purchases=raw["articles"]["warm_min_purchases"],
        catalog_lookback_weeks=raw["catalog"]["lookback_weeks"],
        few_shot_max_days=raw["customers"]["few_shot_max_days"],
    )