"""Environment settings for the standalone RAG pipeline."""

from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def loopback_url(value: str) -> str:
    """Keep prompts and retrieved document text on the local machine."""
    url = urlsplit(value)
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "localhost", "::1"}
        or url.username is not None
        or url.password is not None
        or url.path not in {"", "/"}
        or url.query
        or url.fragment
    ):
        raise ValueError("Ollama must use a loopback HTTP base URL")
    _ = url.port
    return value.rstrip("/")


class RagSettings(BaseSettings):
    """Bound ingestion, retrieval, and local generation through environment settings."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    qdrant_path: Path = Path("artifacts/m4/qdrant")
    qdrant_collection: str = Field(
        "inspectai_documents", pattern=r"^[a-zA-Z0-9_-]{1,64}$"
    )
    embedding_model: str = Field("BAAI/bge-small-en-v1.5", min_length=1)
    embedding_model_dir: Path = Path("artifacts/m4/models/bge-small-en-v1.5")
    embedding_device: Literal["cpu", "cuda"] = "cpu"
    rag_chunk_size: int = Field(512, ge=32, le=512)
    rag_chunk_overlap: int = Field(64, ge=0, le=256)
    rag_top_k: int = Field(5, ge=1, le=10)
    rag_min_score: float = Field(0.75, ge=0, le=1)
    rag_rerank_pool: int = Field(0, ge=0, le=50)
    rag_sentence_limit: int = Field(0, ge=0, le=12)
    rag_verifier_model: str = Field("", pattern=r"^[a-zA-Z0-9_.:/-]{0,120}$")
    rag_min_question_coverage: float = Field(0, ge=0, le=1)
    max_upload_size_mb: int = Field(20, ge=1, le=50)
    llm_provider: Literal["ollama"] = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = Field("qwen2.5:1.5b", pattern=r"^[a-zA-Z0-9_.:/-]{1,120}$")
    ollama_timeout_seconds: float = Field(90, gt=0, le=300)
    ollama_num_gpu: int = Field(0, ge=-1, le=128)

    @field_validator("ollama_model", mode="before")
    @classmethod
    def default_empty_model(cls, value: str) -> str:
        """Support the blank placeholder used by earlier versions of .env."""
        return value or "qwen2.5:1.5b"

    @field_validator("ollama_base_url")
    @classmethod
    def loopback_only(cls, value: str) -> str:
        """Validate the local generation endpoint in environment configuration."""
        return loopback_url(value)

    @model_validator(mode="after")
    def check_index_bounds(self) -> "RagSettings":
        """Check overlap and reranking capacity against their configured limits."""
        if self.rag_chunk_overlap >= self.rag_chunk_size - 2:
            raise ValueError(
                "Chunk overlap must be smaller than the content token budget"
            )
        if 0 < self.rag_rerank_pool < self.rag_top_k:
            raise ValueError("Rerank pool must be at least as large as top K")
        if self.rag_min_question_coverage and not self.rag_verifier_model:
            raise ValueError("Minimum question coverage requires a verifier model")
        return self
