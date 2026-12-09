"""FastAPI application entrypoint and routes."""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException, status

from embedding_api.config import settings
from embedding_api.embedder import E5Embedder
from embedding_api.schemas import EmbedRequest, EmbedResponse, HealthResponse

logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if getattr(app.state, "embedder", None) is None:
        embedder = E5Embedder(
            model_name=settings.model_name,
            revision=settings.model_revision,
            device=settings.device,
            max_seq_length=settings.max_seq_length,
        )
        app.state.embedder = embedder
        if settings.load_model_on_startup:
            embedder.load()
    yield
    logger.info("Shutting down embedding API")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Rest api for generating embeddings with `intfloat/multilingual-e5-large`.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health() -> HealthResponse:
    """Liveness probe."""
    embedder = app.state.embedder
    return HealthResponse(status="ok", model=embedder.model_name, device=embedder.device)


@app.get("/ready", response_model=HealthResponse, tags=["Health"])
def ready() -> HealthResponse:
    embedder = app.state.embedder
    if not embedder.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded yet.",
        )
    return HealthResponse(status="ready", model=embedder.model_name, device=embedder.device)


v1 = APIRouter(prefix="/v1")


@v1.post("/embed", response_model=EmbedResponse, tags=["Embeddings"])
def embed_texts(payload: EmbedRequest) -> EmbedResponse:
    embedder = app.state.embedder
    if not embedder.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded yet.",
        )

    if len(payload.texts) > settings.max_batch_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch size {len(payload.texts)} exceeds max ({settings.max_batch_size}).",
        )

    for i, text in enumerate(payload.texts):
        if len(text) > settings.max_text_chars:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"texts[{i}] exceeds max length ({settings.max_text_chars} chars).",
            )

    start = time.perf_counter()
    try:
        vectors, truncated = embedder.embed(
            payload.texts,
            input_type=payload.input_type,
            normalize=payload.normalize,
        )
    except Exception as exc:
        logger.exception("Embedding inference failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate embeddings.",
        ) from exc

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        "Embedded %d text(s) with input_type=%s in %.2f ms (%d truncated)",
        len(payload.texts),
        payload.input_type.value,
        duration_ms,
        sum(truncated),
    )

    return EmbedResponse(
        model=embedder.model_name,
        dimensions=embedder.dimensions,
        embeddings=vectors,
        truncated=truncated,
    )


app.include_router(v1)


def run() -> None:
    uvicorn.run("embedding_api.main:app", host="0.0.0.0", port=8000)
