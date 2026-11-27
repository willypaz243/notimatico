"""Central runtime configuration for Notimático, loaded from the environment."""

import os

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class QdrantConfig(BaseModel):
    """Vector store connection and collection layout."""

    url: str = "http://localhost:6333"
    collection: str = "umss_noticias"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_device: str = "cpu"
    vector_size: int = 384
    sparse_model: str = "Qdrant/bm25"


class LlmConfig(BaseModel):
    """OpenAI-compatible chat model used to generate the answers.

    The defaults sample instead of decoding greedily: a small quantized
    local model repeats the same sentence forever at ``temperature=0``,
    so the loop guards (penalty, filters, token cap) are part of the
    configuration, not of each call.
    """

    base_url: str = "http://localhost:8080/v1"
    model: str = "swift-1.5-iq3_xxs"
    api_key: SecretStr = SecretStr("")
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    min_p: float = 0.05
    repetition_penalty: float = 1.15
    max_tokens: int = 512
    seed: int = 42
    reasoning_effort: str = "low"

    @model_validator(mode="after")
    def accept_legacy_api_key_variable(self) -> "LlmConfig":
        """Fall back to the legacy environment variable when the nested one is unset.

        Nested fields only read ``NOTIMATICO_LLM__API_KEY``; accepting
        ``LLAMACPP_API_KEY`` keeps environments that predate the rename working.

        Returns:
            The config, with the legacy key applied when it was the only one set.
        """
        if not self.api_key.get_secret_value():
            legacy = os.environ.get("LLAMACPP_API_KEY", "")
            if legacy:
                self.api_key = SecretStr(legacy)
        return self


class ScraperConfig(BaseModel):
    """Source site of the news articles."""

    base_url: str = "https://www.umss.edu.bo"
    news_category: str = "noticias"
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )


class AgentConfig(BaseModel):
    """Retrieval behaviour shared by the agent modes."""

    top_k: int = 5
    candidates: int = 20
    rerank_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    max_searches: int = 3


class Settings(BaseSettings):
    """All runtime configuration, overridable through environment variables.

    Variables use the prefixed nested form ``NOTIMATICO_SECTION__FIELD`` (e.g.
    ``NOTIMATICO_QDRANT__URL``), with the repository ``.env`` file as the local
    source. The prefix keeps unrelated shell variables out of the settings.
    """

    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    scraper: ScraperConfig = Field(default_factory=ScraperConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)

    model_config = SettingsConfigDict(
        env_prefix="NOTIMATICO_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )


def get_settings() -> Settings:
    """Build the settings from the environment.

    Called at bootstrap points (app factory, CLI entry, default builders),
    never at module import time.

    Returns:
        The settings read from the environment and ``.env``.
    """
    return Settings()
