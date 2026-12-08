"""FastAPI service: ``/health``, ``/recommend``, ``/metrics``.

The model bundle directory comes from the ``MODEL_DIR`` env var (default ``artifacts/sasrec``).
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from rescys.serving.metrics import HTTP_LATENCY, RECOMMEND_FALLBACK, RECOMMEND_REQUESTS, REGISTRY
from rescys.serving.predictor import Predictor
from rescys.serving.schemas import (
    HealthResponse,
    RecommendedItem,
    RecommendRequest,
    RecommendResponse,
)

logger = logging.getLogger("rescys.api")


def create_app(predictor: Predictor | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.predictor is None:
            model_dir = os.environ.get("MODEL_DIR", "artifacts/sasrec")
            app.state.predictor = Predictor.from_dir(model_dir)
            logger.info("loaded model bundle from %s", model_dir)
        yield

    app = FastAPI(title="Rescys", version="0.1.0", lifespan=lifespan)
    app.state.predictor = predictor

    @app.middleware("http")
    async def record_latency(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            endpoint = getattr(route, "path", "unmatched")
            HTTP_LATENCY.labels(endpoint, request.method, str(status)).observe(
                time.perf_counter() - start
            )

    @app.get("/health", response_model=HealthResponse)
    def health(response: Response) -> HealthResponse:
        p = app.state.predictor
        if p is None:
            response.status_code = 503
            return HealthResponse(status="loading", model_loaded=False)
        return HealthResponse(status="ok", model_loaded=True, num_items=p.num_items)

    @app.post("/recommend", response_model=RecommendResponse)
    def recommend(req: RecommendRequest) -> RecommendResponse:
        p = app.state.predictor
        if p is None:
            raise HTTPException(503, "model not loaded")
        RECOMMEND_REQUESTS.inc()
        rec = p.recommend(req.history, k=req.k, exclude_seen=req.exclude_seen)
        if rec.fallback:
            RECOMMEND_FALLBACK.inc()
        return RecommendResponse(
            items=[
                RecommendedItem(movie_id=m, title=t, score=s)
                for m, t, s in zip(rec.movie_ids, rec.titles, rec.scores, strict=True)
            ],
            model=rec.model,
            fallback=rec.fallback,
            unknown_ids=rec.unknown_ids,
        )

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
