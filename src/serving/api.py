"""HTTP API of the recommender.

    GET  /health            is the system loaded and as of which date does it answer
    POST /recommendations   {"customer_id": "...", "k": 10} -> ranked articles

The models are loaded once, before the server accepts requests; a request then only
does the per-customer work (see ``src.serving.recommender``). An unknown customer ID
is served as a new customer. Customer IDs travel in the request body, not in the URL,
so they do not end up in access logs.

The API has no authentication: run it on your own machine only.

Usage (from the project root):
    python -m uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
    then open http://127.0.0.1:8000/docs
"""

from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from src.serving.recommender import MAX_ITEMS, Recommender


class RecommendationRequest(BaseModel):
    """What a client asks for."""

    model_config = ConfigDict(extra="forbid")  # a misspelled field is an error, not ignored

    customer_id: str = Field(min_length=1, max_length=64)
    k: int = Field(default=10, ge=1, le=MAX_ITEMS)


class RecommendedItem(BaseModel):
    """One recommended article."""

    article_id: str
    rank: int
    sources: list[str]


class RecommendationResponse(BaseModel):
    """What the client gets back."""

    customer_id: str
    cohort: str
    cutoff: date
    items: list[RecommendedItem]


class Health(BaseModel):
    """State of the service."""

    status: str
    cutoff: date


def create_app(load: Callable[[], Recommender] = Recommender.load) -> FastAPI:
    """Build the application.

    Args:
        load: Creates the recommender at start-up; tests pass a small fake one.

    Returns:
        The FastAPI application.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.recommender = load()  # the server starts listening only after this
        yield

    app = FastAPI(title="H&M Recommender", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> Health:
        return Health(status="ok", cutoff=request.app.state.recommender.cutoff)

    # A plain function (not async): FastAPI runs it in a worker thread, so a request
    # that is computing does not block the health check.
    @app.post("/recommendations")
    def recommendations(body: RecommendationRequest, request: Request) -> RecommendationResponse:
        answer = request.app.state.recommender.recommend(body.customer_id, body.k)
        return RecommendationResponse(
            customer_id=answer.customer_id,
            cohort=answer.cohort,
            cutoff=answer.cutoff,
            items=[RecommendedItem(article_id=i.article_id, rank=i.rank, sources=list(i.sources)) for i in answer.items],
        )

    return app


app = create_app()