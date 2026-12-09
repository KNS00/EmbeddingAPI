"""Wrapper around intfloat/multilingual-e5-large."""

import logging

import torch
from sentence_transformers import SentenceTransformer

from embedding_api.schemas import InputType

logger = logging.getLogger(__name__)


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def apply_e5_prefix(text: str, input_type: InputType) -> str:
    if input_type == InputType.NONE:
        return text
    return f"{input_type.value}: {text}"


class E5Embedder:
    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-large",
        device: str = "auto",
        max_seq_length: int = 512,
        revision: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.device = resolve_device(device)
        self.max_seq_length = max_seq_length
        self.dimensions = 1024
        self._model: SentenceTransformer | None = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        logger.info(
            "Loading model %s (revision=%s) on device=%s",
            self.model_name,
            self.revision or "latest",
            self.device,
        )
        model = SentenceTransformer(self.model_name, device=self.device, revision=self.revision)
        model.max_seq_length = self.max_seq_length
        self._model = model
        self.dimensions = model.get_sentence_embedding_dimension() or 1024
        logger.info("Model %s ready (dimensions=%d)", self.model_name, self.dimensions)

    def embed(
        self,
        texts: list[str],
        input_type: InputType,
        normalize: bool = True,
    ) -> tuple[list[list[float]], list[bool]]:
        """Return (embeddings, truncated) where truncated[i] is True if texts[i] was cut off."""
        if self._model is None:
            raise RuntimeError("Model is not loaded.")

        prefixed = [apply_e5_prefix(text, input_type) for text in texts]
        token_ids = self._model.tokenizer(prefixed, add_special_tokens=True, verbose=False)
        truncated = [len(ids) > self.max_seq_length for ids in token_ids["input_ids"]]

        vectors = self._model.encode(
            prefixed,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        return vectors.tolist(), truncated
