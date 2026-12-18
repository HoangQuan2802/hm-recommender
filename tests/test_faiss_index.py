"""Tests for the FAISS article index and the SASRec query vectors that are searched in it."""

import numpy as np
import pytest
import torch

from src.models.sasrec import SASRec
from src.models.sasrec_infer import encode_histories, recommend
from src.retrieval.faiss_index import ItemIndex

# Four articles in two dimensions.
VECTORS = np.array([[1.0, 0.0], [0.0, 1.0], [3.0, 3.0], [-1.0, 0.0]])
ARTICLE_IDS = np.array(["a1", "a2", "a3", "a4"])

def test_search_returns_article_ids_ordered_by_inner_product():
    lists, scores = ItemIndex(VECTORS, ARTICLE_IDS).search(np.array([[1.0, 0.0], [0.0, 2.0]]), k=3)
    # Query 1 scores 1, 0, 3, -1. The long vector a3 wins: inner product, not cosine.
    assert lists[0] == ["a3", "a1", "a2"]
    assert scores[0].tolist() == [3.0, 1.0, 0.0]
    assert lists[1][:2] == ["a3", "a2"]


def test_asking_for_more_than_the_index_holds_gives_every_article_once():
    lists, scores = ItemIndex(VECTORS, ARTICLE_IDS).search(np.array([[1.0, 0.0]]), k=10)
    assert sorted(lists[0]) == ["a1", "a2", "a3", "a4"]
    assert scores.shape == (1, 4)


def test_wrong_inputs_are_rejected():
    with pytest.raises(ValueError):
        ItemIndex(VECTORS, ARTICLE_IDS[:3])
    with pytest.raises(ValueError):
        ItemIndex(VECTORS[:0], ARTICLE_IDS[:0])

def test_sasrec_query_vectors_give_the_same_ranking_as_recommend():
    torch.manual_seed(0)
    model = SASRec(n_items=6, dim=8, n_blocks=1, n_heads=2, max_len=5)
    histories = {"c1": np.array([1, 2]), "c2": np.array([3, 4, 5]), "c3": np.array([], dtype=np.int64)}
    allowed = np.ones(7, dtype=bool)
    allowed[0] = False  # padding

    customers, vectors = encode_histories(model, histories, torch.device("cpu"), batch_size=1)
    assert customers == ["c1", "c2"]  # no vector for an empty history
    assert vectors.shape == (2, 8)

    item_vectors = model.item_embedding.weight.detach().numpy()[1:]
    lists, _ = ItemIndex(item_vectors, np.arange(1, 7)).search(vectors, k=3)
    expected = recommend(model, histories, allowed, torch.device("cpu"), k=3)
    assert lists == [expected["c1"], expected["c2"]]