"""Unit tests for endpoints, E5 helpers, and input validation."""

import math

import pytest
from fastapi.testclient import TestClient

from embedding_api.embedder import apply_e5_prefix
from embedding_api.schemas import InputType


def test_apply_e5_prefix() -> None:
    assert apply_e5_prefix("hello", InputType.QUERY) == "query: hello"
    assert apply_e5_prefix("hello", InputType.PASSAGE) == "passage: hello"
    assert apply_e5_prefix("hello", InputType.NONE) == "hello"


def test_health_and_ready_when_loaded(client: TestClient) -> None:
    assert client.get("/health").status_code == 200
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"


def test_ready_and_embed_return_503_when_not_loaded(unready_client: TestClient) -> None:
    assert unready_client.get("/ready").status_code == 503
    assert (
        unready_client.post(
            "/v1/embed", json={"texts": ["hello"], "input_type": "query"}
        ).status_code
        == 503
    )


def test_embed_returns_normalized_vectors(client: TestClient) -> None:
    response = client.post(
        "/v1/embed",
        json={"texts": ["Hello", "Hej"], "input_type": "passage", "normalize": True},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "intfloat/multilingual-e5-large"
    assert body["dimensions"] == 8
    assert len(body["embeddings"]) == 2
    assert body["truncated"] == [False, False]

    for vec in body["embeddings"]:
        assert math.isclose(math.sqrt(sum(x * x for x in vec)), 1.0, rel_tol=1e-6)


def test_embed_flags_truncated_texts(client: TestClient) -> None:
    # FakeEmbedder truncates beyond 10 whitespace tokens (prefix counts as one).
    long_text = " ".join(["word"] * 20)
    response = client.post("/v1/embed", json={"texts": ["short", long_text], "input_type": "query"})
    assert response.status_code == 200
    assert response.json()["truncated"] == [False, True]


def test_input_type_is_required(client: TestClient) -> None:
    assert client.post("/v1/embed", json={"texts": ["ok"]}).status_code == 422


def test_unversioned_embed_path_is_gone(client: TestClient) -> None:
    assert client.post("/embed", json={"texts": ["ok"], "input_type": "query"}).status_code == 404


@pytest.mark.parametrize(
    ("texts", "input_type", "expected"),
    [
        pytest.param([], "query", 422, id="empty-list"),
        pytest.param(["ok", "   "], "query", 422, id="whitespace-text"),
        pytest.param(["ok"], "asdf", 422, id="invalid-input-type"),
        pytest.param(["1", "2", "3", "4", "5"], "query", 400, id="batch-too-large"),
        pytest.param(["x" * 201], "query", 400, id="text-too-long"),
    ],
)
def test_validation_rejects_bad_inputs(
    client: TestClient, texts: list[str], input_type: str, expected: int
) -> None:
    response = client.post("/v1/embed", json={"texts": texts, "input_type": input_type})
    assert response.status_code == expected
