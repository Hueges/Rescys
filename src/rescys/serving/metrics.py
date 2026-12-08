"""Prometheus instruments for the API (own registry, so tests and reloads stay clean)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram

REGISTRY = CollectorRegistry()

LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5)

HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    labelnames=("endpoint", "method", "status"),
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)
INFERENCE_LATENCY = Histogram(
    "model_inference_duration_seconds",
    "Model forward pass latency in seconds",
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)
RECOMMEND_REQUESTS = Counter(
    "recommend_requests_total", "Number of /recommend requests served", registry=REGISTRY
)
RECOMMEND_FALLBACK = Counter(
    "recommend_fallback_total",
    "Requests answered by the popularity fallback (no known items in history)",
    registry=REGISTRY,
)
