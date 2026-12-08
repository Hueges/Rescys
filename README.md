# Rescys

SASRec transformer for next-item prediction on MovieLens-1M (PyTorch), benchmarked against popularity baselines with leave-one-out Recall@10 / NDCG@10 and tracked in MLflow. Served via a Dockerized FastAPI service with Prometheus latency metrics and a Grafana dashboard.

Work in progress. See [PLAN.md](PLAN.md) for the full spec.

## Quickstart

```bash
make install   # requires uv
make test
```
