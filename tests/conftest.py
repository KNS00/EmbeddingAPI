"""Shared test fixtures with an in-memory FakeEmbedder (no 2.2 GB download)."""

import math
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from embedding_api.config import settings
from embedding_api.embedder import apply_e5_prefix
from embedding_api.main import app
from embedding_api.schemas import InputType


class FakeEmbedder:
    def __init__(self, ready: bool = True, dimensions: int = 8, max_seq_length: int = 10) -> None:
        self.model_name = "intfloat/multilingual-e5-large"
        self.device = "cpu"
        self.dimensions = dimensions
        self.max_seq_length = max_seq_length
        self._ready = ready

    @property
    def is_ready(self) -> bool:
        return self._ready

    def embed(
        self,
        texts: list[str],
        input_type: InputType,
        normalize: bool = True,
    ) -> tuple[list[list[float]], list[bool]]:
        vectors: list[list[float]] = []
        truncated: list[bool] = []
        for text in texts:
            prefixed = apply_e5_prefix(text, input_type)
            truncated.append(len(prefixed.split()) > self.max_seq_length)
            raw = [
                float((sum(ord(c) for c in prefixed) + i) % 17 + 1) for i in range(self.dimensions)
            ]
            if normalize:
                norm = math.sqrt(sum(v * v for v in raw))
                raw = [v / norm for v in raw]
            vectors.append(raw)
        return vectors, truncated


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(settings, "max_batch_size", 4)
    monkeypatch.setattr(settings, "max_text_chars", 200)
    app.state.embedder = FakeEmbedder(ready=True)
    with TestClient(app) as test_client:
        yield test_client
    app.state.embedder = None


@pytest.fixture
def unready_client() -> Iterator[TestClient]:
    app.state.embedder = FakeEmbedder(ready=False)
    with TestClient(app) as test_client:
        yield test_client
    app.state.embedder = None
