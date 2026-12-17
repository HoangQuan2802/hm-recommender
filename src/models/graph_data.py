"""Tensors for the GraphSAGE model: node features and edges of the training graph.

Input:  graph_edges.parquet, article_features.npz (+ encoder), customers.parquet and the
        index tables from ``data/processed/``.
Output: a :class:`GraphData` object holding
    customer_x   (n_customers, 3)    age (standardised), age-missing flag, newsletter flag
    article_x    (n_articles, 564)   one-hot article features
    edge_index   (2, n_edges)        row 0 = customer_idx, row 1 = article_idx

Customer features contain NO purchase counts or recency on purpose: those would be
computed from the very edges the model must predict (target leakage). A customer's
purchase behaviour reaches the model through the graph itself, as neighbours.
Row i of every feature matrix describes the node with index i.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import PROCESSED_DIR
from src.data.features import load_article_features
from src.data.graph import EDGES_FILE
from src.data.mappings import CUSTOMER_INDEX_FILE

N_CUSTOMER_FEATURES = 3

@dataclass(frozen=True)
class ProfileScaler:
    """Numbers learned from the training customers to standardise age.

    Saved with the model so that customers seen only at serving time are scaled
    in exactly the same way.
    """

    age_median: float
    age_mean: float
    age_std: float


def fit_profile_scaler(profile: pd.DataFrame) -> ProfileScaler:
    """Learn how to standardise age from the training customers.

    Args:
        profile: Customer table with an ``age`` column.

    Returns:
        The scaler. Missing ages are first replaced by the median, then the mean and
        standard deviation of the completed column are taken.
    """
    age = profile["age"].astype("float64")
    filled = age.fillna(age.median())
    return ProfileScaler(float(age.median()), float(filled.mean()), float(filled.std()))


def encode_profiles(profile: pd.DataFrame, scaler: ProfileScaler) -> np.ndarray:
    """Turn customer profiles into the 3 model features.

    Args:
        profile: Customer table with ``age`` and ``fashion_news_frequency``, in the wanted row order.
        scaler: Output of :func:`fit_profile_scaler`.

    Returns:
        Float32 array of shape (rows, 3): standardised age, age-missing flag, newsletter flag.
    """
    age = profile["age"].astype("float64")
    scaled = (age.fillna(scaler.age_median) - scaler.age_mean) / scaler.age_std
    missing = age.isna().astype("float32")
    news = profile["fashion_news_frequency"].isin(["Regularly", "Monthly"]).astype("float32")
    return np.stack([scaled.astype("float32"), missing, news], axis=1)

@dataclass(frozen=True)
class GraphData:
    """Everything the GraphSAGE model reads, as tensors on the CPU."""

    customer_x: torch.Tensor
    article_x: torch.Tensor
    edge_index: torch.Tensor
    scaler: ProfileScaler

    def __post_init__(self) -> None:
        """Check that the edges point to existing nodes."""
        if self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have two rows")
        if int(self.edge_index[0].max()) >= len(self.customer_x) or int(self.edge_index[1].max()) >= len(self.article_x):
            raise ValueError("An edge points to a node that has no features")
        if int(self.edge_index.min()) < 0:
            raise ValueError("Negative node index in edge_index")


def load_graph_data(processed_dir: Path = PROCESSED_DIR) -> GraphData:
    """Load the training graph and its node features.

    Args:
        processed_dir: Folder with the Silver files, mappings, graph and article features.

    Returns:
        The graph tensors. The age scaler is fitted on these (training) customers only.
    """
    edges = pd.read_parquet(processed_dir / EDGES_FILE)
    article_matrix, _ = load_article_features(processed_dir)

    customer_index = pd.read_parquet(processed_dir / CUSTOMER_INDEX_FILE)
    customers = pd.read_parquet(processed_dir / "customers.parquet")
    # Row i must describe customer_idx i, exactly as for the articles.
    profile = customer_index.merge(customers, on="customer_id", how="left").sort_values("customer_idx", ignore_index=True)

    scaler = fit_profile_scaler(profile)
    return GraphData(
        customer_x=torch.from_numpy(encode_profiles(profile, scaler)),
        article_x=torch.from_numpy(article_matrix.toarray()),
        edge_index=torch.tensor(edges[["customer_idx", "article_idx"]].to_numpy().T, dtype=torch.long),
        scaler=scaler,
    ) 