from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Multilingual E5 Embedding API"
    app_version: str = "0.1.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    model_name: str = "intfloat/multilingual-e5-large"
    # Hugging Face commit sha to load. None = latest. It's pinned in the Docker image.
    model_revision: str | None = None
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    max_seq_length: int = Field(default=512, ge=1, le=512)
    max_batch_size: int = Field(default=32, ge=1, le=256)
    max_text_chars: int = Field(default=8000, ge=1, le=100_000)
    load_model_on_startup: bool = True


settings = Settings()
