"""Environment-driven configuration with explicit validation."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

StorageBackend = Literal["memory", "json", "postgres"]
EmbeddingProvider = Literal["hashing", "sentence-transformers", "openai-compatible"]
RetrievalMode = Literal["lexical", "semantic", "hybrid"]
RerankerProvider = Literal["none", "lexical", "cohere", "cross_encoder", "http"]
LLMProvider = Literal["extractive", "openai-compatible"]


class Settings(BaseSettings):
    """All runtime knobs. Environment variables use the ``RAG_`` prefix."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "local"
    log_level: str = "INFO"
    log_json: bool = True

    storage_backend: StorageBackend = "json"
    index_dir: str = "./data/index"
    index_name: str = "default"
    database_url: str = ""

    embedding_provider: EmbeddingProvider = "hashing"
    embedding_dim: int = 384
    embedding_model: str = "local-hashing-v1"
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model_name: str = ""
    embedding_batch_size: int = 64

    chunk_size: int = 900
    chunk_overlap: int = 150
    min_chunk_chars: int = 80

    retrieval_mode: RetrievalMode = "hybrid"
    top_k: int = 10
    candidate_k: int = 30
    hybrid_alpha: float = 0.5
    rrf_k: int = 60

    reranker_provider: RerankerProvider = "lexical"
    reranker_model: str = ""
    reranker_base_url: str = ""
    reranker_api_key: str = ""
    reranker_top_n: int = 5
    min_rerank_score: float = 0.0

    llm_provider: LLMProvider = "extractive"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_temperature: float | None = 0.0
    llm_max_tokens: int = 0
    llm_retries: int = 0
    llm_parameters: dict[str, Any] = {}
    llm_prompt_template: str = ""
    llm_input_price_per_1k: float = 0.0
    llm_output_price_per_1k: float = 0.0
    min_confidence: float = 0.25
    max_context_chars: int = 6000
    max_sentences_per_answer: int = 4
    conflict_margin: float = 0.08

    @field_validator("top_k", "candidate_k", "chunk_size", "reranker_top_n")
    @classmethod
    def positive_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError("value must be >= 1")
        return value

    @field_validator("embedding_dim", "chunk_overlap", "min_chunk_chars")
    @classmethod
    def non_negative_int(cls, value: int) -> int:
        if value < 0:
            raise ValueError("value must be >= 0")
        return value

    @field_validator("hybrid_alpha", "min_confidence", "min_rerank_score")
    @classmethod
    def unit_float(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("value must be between 0 and 1")
        return value

    @field_validator("llm_temperature")
    @classmethod
    def valid_llm_temperature(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError("value must be between 0 and 1")
        return value

    @field_validator("rrf_k")
    @classmethod
    def rrf_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("rrf_k must be >= 1")
        return value

    @field_validator("llm_max_tokens")
    @classmethod
    def non_negative_llm_max_tokens(cls, value: int) -> int:
        if value < 0:
            raise ValueError("llm_max_tokens must be >= 0")
        return value

    @field_validator("llm_retries")
    @classmethod
    def valid_llm_retries(cls, value: int) -> int:
        if not 0 <= value <= 5:
            raise ValueError("llm_retries must be between 0 and 5")
        return value

    @field_validator("llm_input_price_per_1k", "llm_output_price_per_1k")
    @classmethod
    def non_negative_llm_price(cls, value: float) -> float:
        if value < 0:
            raise ValueError("LLM token prices must be >= 0")
        return value

    @model_validator(mode="after")
    def validate_relationships(self) -> Settings:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be >= top_k")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.embedding_provider == "hashing" and self.embedding_dim < 8:
            raise ValueError("hashing embedding_dim must be >= 8")
        if self.storage_backend == "postgres" and not self.database_url:
            raise ValueError("database_url is required for the postgres backend")
        if self.embedding_provider == "openai-compatible" and not self.embedding_base_url:
            raise ValueError("embedding_base_url is required for openai-compatible embeddings")
        if self.reranker_provider == "cohere" and not self.reranker_api_key:
            raise ValueError("reranker_api_key is required for cohere reranking")
        if self.reranker_provider == "http" and not self.reranker_base_url:
            raise ValueError("reranker_base_url is required for http reranking")
        if self.llm_provider == "openai-compatible" and not self.llm_base_url:
            raise ValueError("llm_base_url is required for openai-compatible generation")
        return self

    @property
    def index_path(self) -> str:
        return f"{self.index_dir.rstrip('/')}/{self.index_name}.json"

    def public_dict(self) -> dict[str, object]:
        """Config summary safe to log (no credentials)."""
        return {
            key: getattr(self, key)
            for key in (
                "env",
                "storage_backend",
                "embedding_provider",
                "embedding_model",
                "embedding_dim",
                "retrieval_mode",
                "top_k",
                "candidate_k",
                "reranker_provider",
                "llm_provider",
            )
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
