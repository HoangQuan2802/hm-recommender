"""Tests for the GraphSAGE input tensors, on a tiny hand-made data folder.

The customer index is deliberately stored in a shuffled order: the features must
still line up with the node numbers, because the graph only remembers numbers.
"""

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix, save_npz

from src.data.features import ARTICLE_ENCODER_FILE, ARTICLE_MATRIX_FILE
from src.data.graph import EDGES_FILE
from src.data.mappings import CUSTOMER_INDEX_FILE
from src.models.graph_data import GraphData, ProfileScaler, encode_profiles, fit_profile_scaler, load_graph_data

# Ages 20, 30, missing, 40: median 30; after filling, mean 30 and standard deviation sqrt(200 / 3).
PROFILE = pd.DataFrame(
    {
        "age": [20.0, 30.0, None, 40.0],
        "fashion_news_frequency": ["Regularly", "NONE", None, "Monthly"],
    }
)
STD = (200 / 3) ** 0.5

def test_scaler_learns_median_mean_and_std_with_missing_ages_filled():
    scaler = fit_profile_scaler(PROFILE)
    assert scaler.age_median == 30.0
    assert scaler.age_mean == pytest.approx(30.0)
    assert scaler.age_std == pytest.approx(STD)


def test_profiles_are_encoded_by_hand_computed_values():
    features = encode_profiles(PROFILE, fit_profile_scaler(PROFILE))
    assert features.dtype == np.float32 and features.shape == (4, 3)
    np.testing.assert_allclose(features[:, 0], [-10 / STD, 0, 0, 10 / STD], atol=1e-6)  # missing age -> median -> 0
    assert features[:, 1].tolist() == [0, 0, 1, 0]  # the age-missing flag
    assert features[:, 2].tolist() == [1, 0, 0, 1]  # newsletter: Regularly and Monthly count, NONE and missing do not


def test_a_new_customer_is_scaled_with_the_saved_numbers():
    scaler = fit_profile_scaler(PROFILE)
    new_customer = pd.DataFrame({"age": [40.0], "fashion_news_frequency": ["NONE"]})
    # Same age as the last training customer, so the same standardised value, whatever else is in the table.
    assert encode_profiles(new_customer, scaler)[0, 0] == encode_profiles(PROFILE, scaler)[3, 0]

def test_graph_data_rejects_edges_to_missing_nodes():
    customer_x, article_x = torch.zeros(2, 3), torch.zeros(3, 4)
    scaler = ProfileScaler(30.0, 30.0, 10.0)
    GraphData(customer_x, article_x, torch.tensor([[0, 1], [0, 2]]), scaler)  # valid: no error
    for bad in ([[0, 2], [0, 1]], [[0, 1], [0, 3]], [[0, -1], [0, 1]]):  # customer 2, article 3, negative index
        with pytest.raises(ValueError):
            GraphData(customer_x, article_x, torch.tensor(bad), scaler)

def test_loaded_features_line_up_with_node_numbers(tmp_path):
    # customer_index in shuffled order: cC is node 2, cA node 0, cB node 1.
    pd.DataFrame({"customer_id": ["cC", "cA", "cB"], "customer_idx": [2, 0, 1]}).to_parquet(tmp_path / CUSTOMER_INDEX_FILE)
    pd.DataFrame(
        {"customer_id": ["cB", "cC", "cA"], "age": [30.0, 40.0, 20.0], "fashion_news_frequency": ["NONE", "Regularly", "NONE"]}
    ).to_parquet(tmp_path / "customers.parquet")
    pd.DataFrame({"customer_idx": [0, 1, 2], "article_idx": [1, 3, 0], "n_days": [1, 1, 1]}).to_parquet(tmp_path / EDGES_FILE)
    articles = csr_matrix(np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.float32))
    save_npz(tmp_path / ARTICLE_MATRIX_FILE, articles)
    joblib.dump({}, tmp_path / ARTICLE_ENCODER_FILE)  # load_article_features also opens the encoder

    graph = load_graph_data(tmp_path)

    # Node 0 is cA (age 20), node 1 is cB (30), node 2 is cC (40); ages 20, 30, 40 have mean 30 and std 10.
    np.testing.assert_allclose(graph.customer_x[:, 0].numpy(), [-1.0, 0.0, 1.0], atol=1e-6)
    assert graph.customer_x[:, 2].tolist() == [0, 0, 1]  # only cC (node 2) gets the newsletter
    assert graph.edge_index.tolist() == [[0, 1, 2], [1, 3, 0]]
    assert graph.edge_index.dtype == torch.long
    assert torch.equal(graph.article_x, torch.from_numpy(articles.toarray()))