"""Request / response models for the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    history: list[int] = Field(
        default_factory=list,
        max_length=1000,
        description="MovieLens movie IDs the user interacted with, oldest first",
        examples=[[1, 2571, 260, 1196]],
    )
    k: int = Field(10, ge=1, le=100)
    exclude_seen: bool = True


class RecommendedItem(BaseModel):
    movie_id: int
    title: str | None
    score: float


class RecommendResponse(BaseModel):
    items: list[RecommendedItem]
    model: Literal["sasrec", "mostpop"]
    fallback: bool
    unknown_ids: list[int]


class HealthResponse(BaseModel):
    status: Literal["ok", "loading"]
    model_loaded: bool
    num_items: int | None = None
