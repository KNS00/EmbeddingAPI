ARG MODEL_NAME=intfloat/multilingual-e5-large
# Pinned Hugging Face commit. Bump this to upgrade the model.
ARG MODEL_REVISION=3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3

# ---- Stage 1: download model weights (cached until MODEL_REVISION changes) ----
FROM python:3.12-slim AS model

ARG MODEL_NAME
ARG MODEL_REVISION

RUN pip install --no-cache-dir "huggingface_hub>=0.25,<2"

RUN python -c "\
from huggingface_hub import snapshot_download; \
snapshot_download( \
    repo_id='${MODEL_NAME}', \
    revision='${MODEL_REVISION}', \
    cache_dir='/hf-cache/hub', \
    allow_patterns=[ \
        'model.safetensors', 'config.json', 'modules.json', \
        'sentence_bert_config.json', '1_Pooling/config.json', \
        'tokenizer.json', 'tokenizer_config.json', \
        'special_tokens_map.json', 'sentencepiece.bpe.model', \
    ], \
)"

# ---- Stage 2: install Python dependencies, then the project ----
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

# ---- Stage 3: runtime image ----
FROM python:3.12-slim AS runtime

ARG MODEL_NAME
ARG MODEL_REVISION

RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME="/home/appuser/.cache/huggingface" \
    HF_HUB_OFFLINE=1 \
    MODEL_NAME=${MODEL_NAME} \
    MODEL_REVISION=${MODEL_REVISION}

COPY --from=model --chown=appuser:appuser /hf-cache /home/appuser/.cache/huggingface
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appuser /app/src /app/src

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "embedding_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
