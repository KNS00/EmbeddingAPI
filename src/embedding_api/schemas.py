from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class InputType(StrEnum):
    """Prefix mode expected by intfloat/multilingual-e5-large."""

    QUERY = "query"
    PASSAGE = "passage"
    NONE = "none"


class EmbedRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "texts": ["What is a pension fund?", "Hvad er et pensionsselskab?"],
                    "input_type": "query",
                    "normalize": True,
                }
            ]
        }
    )

    texts: list[str] = Field(..., min_length=1, description="Non-empty list of texts to embed.")
    input_type: InputType = Field(
        ...,
        description=(
            "E5 prefix applied to each text. Use 'query' for search queries, "
            "'passage' for documents being indexed, or 'none' for no prefix."
        ),
    )
    normalize: bool = Field(
        default=True,
        description="Apply L2-normalization to the embeddings.",
    )

    @field_validator("texts")
    @classmethod
    def check_non_empty_strings(cls, texts: list[str]) -> list[str]:
        for i, text in enumerate(texts):
            if not text.strip():
                raise ValueError(f"texts[{i}] must not be empty or whitespace-only.")
        return texts


class EmbedResponse(BaseModel):
    model: str
    dimensions: int
    embeddings: list[list[float]]
    truncated: list[bool] = Field(
        description=(
            "Per-text flag, aligned with `embeddings`. True if the text exceeded the model's "
            "max token length and was cut off before embedding."
        ),
    )


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
