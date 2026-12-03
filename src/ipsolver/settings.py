from __future__ import annotations

import os
import warnings
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from ollama import Client as OllamaClient
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
HTTP_TIMEOUT = 10.0


class Settings(BaseSettings):
    """
    Application configuration loaded and validated from environment variables.

    Construction is offline-only. Call `verify_model_available()` once at
    application startup to check the selected backend over the network.
    """

    MODE: Literal["local", "cloud"] = "local"
    OLLAMA_MODEL: str = Field(default="qwen3:1.7b", min_length=1)
    OPENROUTER_MODEL: str = Field(default="openrouter/free", min_length=1)
    MAX_TOKENS: int = Field(default=16384, gt=8192)
    CONTEXT_LENGTH: int = Field(default=16384, gt=8192)
    MAX_RAM: int = Field(default=10, ge=10)

    OPENROUTER_API_KEY: SecretStr = SecretStr("")
    OPENROUTER_FALLBACK_MODELS: str = Field(default="")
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

    ENABLE_LLMLINGUA: int = Field(default=0, ge=0, le=1)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Offline validation (runs on construction)
    # ------------------------------------------------------------------

    @field_validator("OLLAMA_LOCAL_URL", "SANDBOX_LOCAL_URL", "OLLAMA_HOST")
    @classmethod
    def check_urls(cls, v: str) -> str:
        parsed = urlparse(v)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Invalid HTTP(S) URL: {v}")
        return v

    @model_validator(mode="after")
    def warn_missing_git_credentials(self) -> Settings:
        # A field validator would never run here: defaults are not validated,
        # so an unset variable would silently skip the warning.
        for name in (
            "GIT_AUTHOR_NAME",
            "GIT_AUTHOR_EMAIL",
            "GIT_COMMITTER_NAME",
            "GIT_COMMITTER_EMAIL",
        ):
            if not getattr(self, name).strip():
                warnings.warn(
                    f"{name} is not set in environment variables.",
                    UserWarning,
                    stacklevel=2,
                )
        return self

    @model_validator(mode="after")
    def require_cloud_credentials(self) -> Settings:
        if (
            self.MODE == "cloud"
            and not self.OPENROUTER_API_KEY.get_secret_value().strip()
        ):
            raise ValueError("OPENROUTER_API_KEY must be set when MODE is 'cloud'.")
        return self

    @model_validator(mode="after")
    def enforce_min_token_floor(self) -> Settings:
        # Runs after all fields (including MAX_RAM) are validated.
        min_floor = self.MAX_RAM * 1024
        if self.MAX_TOKENS < min_floor:
            warnings.warn(
                f"MAX_TOKENS={self.MAX_TOKENS} is below the floor of {min_floor}; raising it.",
                UserWarning,
                stacklevel=2,
            )
            self.MAX_TOKENS = min_floor
        if self.CONTEXT_LENGTH < min_floor:
            warnings.warn(
                f"CONTEXT_LENGTH={self.CONTEXT_LENGTH} is below the floor of {min_floor}; raising it.",
                UserWarning,
                stacklevel=2,
            )
            self.CONTEXT_LENGTH = min_floor
        return self

    # ------------------------------------------------------------------
    # Online verification (call explicitly at startup)
    # ------------------------------------------------------------------

    def verify_model_available(self) -> None:
        """Check only the backend selected by MODE."""
        if self.MODE == "local":
            self.verify_ollama_model()
        else:
            self.verify_openrouter_model()

    def verify_ollama_model(self) -> None:
        client = OllamaClient(host=self.OLLAMA_LOCAL_URL)
        try:
            available = {m.model for m in client.list().models}
        finally:
            client.close()

        # Ollama lists untagged models as ":latest".
        wanted = (
            self.OLLAMA_MODEL
            if ":" in self.OLLAMA_MODEL
            else f"{self.OLLAMA_MODEL}:latest"
        )
        if wanted not in available:
            raise ValueError(
                f"OLLAMA_MODEL '{self.OLLAMA_MODEL}' is not available at "
                f"{self.OLLAMA_LOCAL_URL}. Available models: {sorted(m for m in available if m)}"
            )

    def verify_openrouter_model(self) -> None:
        api_key = self.OPENROUTER_API_KEY.get_secret_value().strip()
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        try:
            resp = httpx.get(
                OPENROUTER_MODELS_URL, headers=headers, timeout=HTTP_TIMEOUT
            )
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as e:
            raise ValueError(
                f"Failed to fetch available models from OpenRouter: {e}"
            ) from e

        # Response shape: {"data": [{"id": "vendor/model", "supported_parameters": [...]}, ...]}
        models_by_id: dict[str, dict[str, Any]] = {
            m["id"]: m
            for m in payload.get("data", [])
            if isinstance(m, dict) and m.get("id")
        }

        def _validate_entry(model_id: str, setting_name: str) -> None:
            meta = models_by_id.get(model_id)
            if meta is None:
                raise ValueError(
                    f"{setting_name} '{model_id}' is not available on OpenRouter."
                )
            if model_id != "openrouter/free" and "supported_parameters" in meta:
                params = meta["supported_parameters"] or []
                if "tools" not in params:
                    raise ValueError(
                        f"{setting_name} '{model_id}' does not support tool calling on OpenRouter."
                    )

        _validate_entry(self.OPENROUTER_MODEL.strip(), "OPENROUTER_MODEL")
        valid_fallbacks: list[str] = []
        for raw_fallback in self.OPENROUTER_FALLBACK_MODELS.split(","):
            fallback = raw_fallback.strip()
            if not fallback:
                continue
            try:
                _validate_entry(fallback, "OPENROUTER_FALLBACK_MODELS")
                if fallback not in valid_fallbacks:
                    valid_fallbacks.append(fallback)
            except ValueError as e:
                warnings.warn(
                    f"Invalid fallback model '{fallback}' in OPENROUTER_FALLBACK_MODELS: {e}",
                    UserWarning,
                    stacklevel=2,
                )

        if not valid_fallbacks and self.OPENROUTER_MODEL.strip() != "openrouter/free":
            # openrouter/free is always a valid fallback returning a default model decided by the service, so we ensure at least that one is present.
            valid_fallbacks = ["openrouter/free"]

        self.OPENROUTER_FALLBACK_MODELS = ",".join(valid_fallbacks)
        os.environ["OPENROUTER_FALLBACK_MODELS"] = self.OPENROUTER_FALLBACK_MODELS

    def export_to_environ(self) -> None:
        """Write all validated settings (including secrets) into os.environ."""
        for name, value in self.model_dump().items():
            if isinstance(value, SecretStr):
                raw = value.get_secret_value()
            else:
                raw = str(value)
            os.environ[name] = raw
