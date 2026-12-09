# Multilingual E5 Embedding API
Python RestAPI til at køre inferens med text embeddings fra [`intfloat/multilingual-e5-large`](https://huggingface.co/intfloat/multilingual-e5-large).


### Prerequisites
- uv eller Docker

### Start
Ved første kørsel af API'et vil Hugging Face downloade `intfloat/multilingual-e5-large` fra Hugging Face, som fylder ca 2.2GB.

Start API'et ved følgende kommando i repoet:
```bash
uv run serve
```

### Swagger Dokumentation
Swagger dokumentationen åbnes i port 8000: [http://localhost:8000/docs](http://localhost:8000/docs) 


### Test af API'et
Lad applikationen køre i et terminalvindue og åben et nyt.

Tjek, om applikationen kører:
```bash
curl http://localhost:8000/health
```

Tjek, om modellen er downloadet og er klar til brug:
```bash
curl http://localhost:8000/ready
```

Kør inferens, f.eks med følgende script:
```bash
curl -X POST http://localhost:8000/v1/embed \
    -H "Content-Type: application/json" \
  -d '{
    "texts": ["What is a pension fund?", "Så kører det", "Vi er klar!"],
    "input_type": "query",
    "normalize": true
  }'
```

---

## Kørsel af test

```bash
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
```

---

## Kørsel med Docker
```bash
docker build -t multilingual-e5-api .
docker run --rm -p 8000:8000 multilingual-e5-api
```
