from __future__ import annotations

import warnings
from urllib.parse import urlparse

from ollama import Client as OllamaClient
from pydantic import Field, SecretStr, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application configuration loaded and validated from environment variables.
    """

    OLLAMA_MODEL: str = Field(default="qwen3:1.7b", min_length=1)
    OPENROUTER_MODEL: str = Field(
        default="baidu/ernie-5.5-flash-preview:free", min_length=1
    )
    MAX_TOKENS: int = Field(default=16384, gt=0)
    CONTEXT_LENGTH: int = Field(default=16384, gt=0)
    MAX_RAM: int = Field(default=10, gt=0)

    OPENROUTER_API_KEY: SecretStr = SecretStr("")
    GIT_AUTHOR_NAME: str = ""
    GIT_AUTHOR_EMAIL: str = ""
    GIT_COMMITTER_NAME: str = ""
    GIT_COMMITTER_EMAIL: str = ""
    GIT_PASSWORD: SecretStr = SecretStr("")

    OLLAMA_LOCAL_URL: str = "http://ollama:11434"
    SANDBOX_LOCAL_URL: str = "http://sandbox:8080"
    OLLAMA_HOST: str = "http://ollama:11434"

    OLLAMA_KEEP_ALIVE: int = Field(default=-1, ge=-1)
    OLLAMA_NUM_PARALLEL: int = Field(default=1, ge=1)
    OLLAMA_MAX_LOADED_MODELS: int = Field(default=1, ge=1)

    ENABLE_LLMLINGUA: bool = False

    @field_validator("OLLAMA_LOCAL_URL", "SANDBOX_LOCAL_URL", "OLLAMA_HOST")
    @classmethod
    def check_urls(cls, v: str) -> str:
        parsed = urlparse(v)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Invalid HTTP(S) URL: {v}")
        return v

    @field_validator(
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
    )
    @classmethod
    def warn_missing_git_credentials(cls, v: str, info: ValidationInfo) -> str:
        if not v.strip():
            warnings.warn(
                f"{info.field_name} is not set in environment variables.",
                UserWarning,
                stacklevel=2,
            )
        return v

    @model_validator(mode="after")
    def enforce_min_token_floor(self) -> Settings:
        # Runs after all fields (including MAX_RAM) are validated
        min_floor = self.MAX_RAM * 1024
        object.__setattr__(self, "MAX_TOKENS", max(self.MAX_TOKENS, min_floor))
        object.__setattr__(self, "CONTEXT_LENGTH", max(self.CONTEXT_LENGTH, min_floor))
        return self

    def verify_ollama_model(self) -> None:
        """
        Verify at runtime that OLLAMA_MODEL is available on the configured Ollama host.
        Call this during application startup rather than config initialization.
        """
        client: OllamaClient = OllamaClient(host=self.OLLAMA_LOCAL_URL)
        try:
            available_models = [m.model for m in client.list().models]
        finally:
            client.close()

        if self.OLLAMA_MODEL not in available_models:
            raise ValueError(
                f"OLLAMA_MODEL '{self.OLLAMA_MODEL}' is not available at "
                f"{self.OLLAMA_LOCAL_URL}. Available models: {available_models}"
            )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
