"""Tests for the HTTP API, with a fake recommender so that no model or data is needed."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from src.serving.api import create_app
from src.serving.recommender import Item, Recommendation


class FakeRecommender:
    """Answers with fixed articles and remembers what it was asked."""

    cutoff = date(2020, 9, 23)

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def recommend(self, customer_id: str, k: int) -> Recommendation:
        self.calls.append((customer_id, k))
        items = tuple(Item(f"article-{rank}", rank, ("popularity",)) for rank in range(1, k + 1))
        return Recommendation(customer_id, "new_no_history", self.cutoff, items)


@pytest.fixture
def fake() -> FakeRecommender:
    return FakeRecommender()


@pytest.fixture
def client(fake):
    # "with" runs the start-up code, exactly as a real server would.
    with TestClient(create_app(load=lambda: fake)) as client:
        yield client


def test_model_is_loaded_once_at_start_up():
    loads = []

    def load() -> FakeRecommender:
        loads.append(1)
        return FakeRecommender()

    with TestClient(create_app(load=load)) as client:
        client.get("/health")
        client.post("/recommendations", json={"customer_id": "a"})
        client.post("/recommendations", json={"customer_id": "b"})

    assert len(loads) == 1


def test_health_reports_the_cutoff(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "cutoff": "2020-09-23"}


def test_recommendation_has_the_documented_shape(client, fake):
    response = client.post("/recommendations", json={"customer_id": "abc", "k": 2})

    assert response.status_code == 200
    assert fake.calls == [("abc", 2)]
    assert response.json() == {
        "customer_id": "abc",
        "cohort": "new_no_history",
        "cutoff": "2020-09-23",
        "items": [
            {"article_id": "article-1", "rank": 1, "sources": ["popularity"]},
            {"article_id": "article-2", "rank": 2, "sources": ["popularity"]},
        ],
    }


def test_k_defaults_to_ten(client, fake):
    client.post("/recommendations", json={"customer_id": "abc"})

    assert fake.calls == [("abc", 10)]


@pytest.mark.parametrize("body", [
    {},                                  # no customer
    {"customer_id": ""},                 # empty
    {"customer_id": "x" * 65},           # too long
    {"customer_id": "abc", "k": 0},
    {"customer_id": "abc", "k": 101},
    {"customer_id": "abc", "K": 5},      # misspelled field
])
def test_bad_input_is_rejected_before_the_model(client, fake, body):
    response = client.post("/recommendations", json=body)

    assert response.status_code == 422
    assert fake.calls == []


def test_customer_id_is_not_accepted_in_the_url(client):
    assert client.get("/recommendations", params={"customer_id": "abc"}).status_code == 405