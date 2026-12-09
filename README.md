# Multilingual E5 Embedding API

A REST API in Python (FastAPI) for generating text embeddings with [`intfloat/multilingual-e5-large`](https://huggingface.co/intfloat/multilingual-e5-large).

## Running the API

You need either uv or Docker. Pick one of the options below. All of them serve the API on port 8000.

### Option 1: uv (recommended for local testing)

```bash
uv run serve
```

uv installs Python 3.12 and all dependencies automatically. On first start the model, with size around 2.2 GB, is downloaded from Hugging Face.

### Option 2: Docker, prebuilt image from GitHub

```bash
docker run --rm -p 8000:8000 ghcr.io/kns00/embeddingapi:latest
```

The image is built by CI and already contains the model, so nothing is downloaded at startup.

### Option 3: Docker, build the image yourself

```bash
docker build -t multilingual-e5-api .
docker run --rm -p 8000:8000 multilingual-e5-api
```

## Swagger documentation

Once the API is running, open [http://localhost:8000/docs](http://localhost:8000/docs) to explore and try the endpoints in the browser.

## Trying the API

The commands are the same no matter which option you used to start it. Keep the API running and open a new terminal.

Check that the API is running:
```bash
curl http://localhost:8000/health
```

Check that the model is loaded and ready:
```bash
curl http://localhost:8000/ready
```

Generate embeddings:
```bash
curl -X POST http://localhost:8000/v1/embed \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["What is a pension fund?", "Hvad er et pensionsselskab?"],
    "input_type": "query",
    "normalize": true
  }'
```

### Request fields

| Field | Required | Description |
|---|---|---|
| `texts` | yes | List of texts to embed (max 32 texts, max 8000 characters each). |
| `input_type` | yes | `query` for search queries, `passage` for documents being indexed, `none` for no prefix. |
| `normalize` | no (default `true`) | L2-normalize the embeddings, so dot product equals cosine similarity. |

### Response

```json
{
  "model": "intfloat/multilingual-e5-large",
  "dimensions": 1024,
  "embeddings": [[0.0123, -0.0456, ...], [...]],
  "truncated": [false, false]
}
```

`truncated[i]` is `true` if text `i` was longer than the model's 512-token limit and was cut off.

### Errors

| Status | When |
|---|---|
| `422` | Malformed input (empty list, empty text, unknown `input_type`, missing field). |
| `400` | Too many texts or a text that is too long. |
| `503` | The model is not loaded yet. |
| `500` | Inference failed (details are logged server-side). |

## Configuration

Settings are read from environment variables (or a `.env` file). See [`.env.example`](.env.example) for all options, e.g. `DEVICE`, `MAX_BATCH_SIZE` and `MAX_TEXT_CHARS`.

## Running the tests

The unit tests use an in-memory `FakeEmbedder`, so they run in milliseconds without downloading the model.

```bash
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
```

## CI/CD

GitHub Actions (`.github/workflows/ci.yml`) runs on every push:

1. Lint and unit tests.
2. Build the Docker image and smoke test it (wait for `/ready`, then a real `/v1/embed` call).
3. On `main`: push the image to GitHub Container Registry.
