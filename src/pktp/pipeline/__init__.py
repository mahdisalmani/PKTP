"""From nothing to embeddings: problems -> generate -> judge -> embed.

Needs GPUs and `pip install -e ".[pipeline]"`. Everything after this package is CPU-friendly.
"""
from pathlib import Path

DATA = Path("data")


def problems_path(benchmark: str) -> Path:
    return DATA / "problems" / f"{benchmark}.jsonl"


def rollouts_path(model: str, benchmark: str) -> Path:
    return DATA / "rollouts" / model / f"{benchmark}.jsonl"


def embeddings_path(model: str, benchmark: str) -> Path:
    return DATA / "embeddings" / model / f"{benchmark}.npz"
