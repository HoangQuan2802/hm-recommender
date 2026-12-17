"""Tests for the SASRec model, using a very small model on a few hand-made sequences.

A tiny model (20 items, 16 dimensions) keeps the tests fast and runnable on a
CPU in CI. The most important test checks that a position cannot see the future.
"""

import pytest
import torch

from src.models.sasrec import SASRec

N_ITEMS, MAX_LEN, DIM = 20, 6, 16

# Two left-padded sequences and one made only of padding.
INPUTS = torch.tensor(
    [
        [0, 0, 3, 5, 7, 9],
        [1, 2, 3, 4, 5, 6],
        [0, 0, 0, 0, 0, 0],
    ]
)


@pytest.fixture
def model() -> SASRec:
    """A small model in evaluation mode (dropout off, so results are repeatable)."""
    torch.manual_seed(0)
    return SASRec(N_ITEMS, max_len=MAX_LEN, dim=DIM, n_blocks=2, n_heads=2).eval()

def test_output_shapes_and_no_nan_even_with_padding(model):
    with torch.no_grad():
        hidden = model(INPUTS)
        scores = model.score_items(hidden)
    assert hidden.shape == (3, MAX_LEN, DIM)
    assert scores.shape == (3, MAX_LEN, N_ITEMS + 1)  # item numbers 1..20 plus padding column 0
    # The all-padding row is the case that produces NaN when the mask is built carelessly.
    assert not torch.isnan(hidden).any()


def test_a_position_cannot_see_the_future(model):
    changed = INPUTS.clone()
    changed[:, 4] = changed[:, 4] % N_ITEMS + 1  # a different item at position 4
    with torch.no_grad():
        before, after = model(INPUTS), model(changed)
    assert torch.allclose(before[:, :4], after[:, :4], atol=1e-6)  # earlier positions are unaffected
    assert not torch.allclose(before[1, 4], after[1, 4], atol=1e-6)  # the changed position reacts


def test_evaluation_mode_is_repeatable(model):
    with torch.no_grad():
        assert torch.equal(model(INPUTS), model(INPUTS))


def test_padding_has_a_zero_vector_and_receives_no_learning_signal(model):
    assert torch.count_nonzero(model.item_embedding.weight[0]) == 0
    model.train()
    hidden = model(INPUTS[:2])
    model.score_items(hidden)[:, :, 1:].square().mean().backward()
    gradient = model.item_embedding.weight.grad
    assert torch.count_nonzero(gradient[0]) == 0  # the padding row never changes
    assert torch.count_nonzero(gradient[1:]) > 0  # real items do learn


def test_scores_are_dot_products_with_the_item_embeddings(model):
    hidden = torch.randn(2, DIM)
    expected = hidden[0] @ model.item_embedding.weight[7]
    assert torch.allclose(model.score_items(hidden)[0, 7], expected, atol=1e-6)