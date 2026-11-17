from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Setting(BaseSettings):
    """
    A class to validate environment variables and provide default values for settings.

    Attributes:
        OLLAMA_MODEL (str): The model name for Ollama, default is "qwen3:1.7b".
        MAX_TOKENS (int): The maximum number of tokens for the model, default is 16384.
        CONTEX_LENGTH (int): The context length for the model, default is 16384.
        OPENROUTER_API_KEY (str): The API key for OpenRouter, default is an empty string.
        GIT_AUTHOR_NAME (str): The name of the Git author, default is "".
        GIT_AUTHOR_EMAIL (str): The email of the Git author, default is "".
        GIT_COMMITTER_NAME (str): The name of the Git committer, default is "".
        GIT_COMMITTER_EMAIL (str): The email of the Git committer, default is "".
        GIT_PASSWORD (str): The password for Git, default is an empty string.
        OLLAMA_LOCAL_URL (str): The local URL for Ollama, default is "http://ollama:11434".
        SANDBOX_LOCAL_URL (str): The local URL for Sandbox, default is "http://sandbox:8080".
        OLLAMA_HOST (str): The host for Ollama, default is "http://ollama:11434" or "0.0.0.0".
        OLLAMA_KEEP_ALIVE (int): Whether to keep Ollama alive, default is -1.
        OLLAMA_NUM_PARALLEL (int): The number of parallel processes for Ollama, default is 1.
        OLLAMA_MAX_LOADED_MODELS (int): The maximum number of loaded models for Ollama, default is 1.
    """

    OLLAMA_MODEL: str = "qwen3:1.7b"
    MAX_TOKENS: int = 16384
    CONTEXT_LENGTH: int = 16384
    OPENROUTER_API_KEY: str = ""
    GIT_AUTHOR_NAME: str = ""
    GIT_AUTHOR_EMAIL: str = ""
    GIT_COMMITTER_NAME: str = ""
    GIT_COMMITTER_EMAIL: str = ""
    GIT_PASSWORD: str = ""
    OLLAMA_LOCAL_URL: str = "http://ollama:11434"
    SANDBOX_LOCAL_URL: str = "http://sandbox:8080"
    OLLAMA_HOST: str = "http://ollama:11434"
    OLLAMA_KEEP_ALIVE: int = -1
    OLLAMA_NUM_PARALLEL: int = 1
    OLLAMA_MAX_LOADED_MODELS: int = 1

    @field_validator("OLLAMA_LOCAL_URL", "SANDBOX_LOCAL_URL", "OLLAMA_HOST")
    @classmethod
    def check_urls(cls, v: str) -> str:
        """
        Check if the URLs for Ollama and Sandbox are valid.

        Raises:
            ValueError: If any of the URLs are invalid.
        """
        from urllib.parse import urlparse

        parsed_url = urlparse(v)
        if not all([parsed_url.scheme, parsed_url.netloc]):
            raise ValueError(f"Invalid URL: {v}")

        return v

    # TODO: Add validation for API keys and other sensitive information.
    # TODO: Add validation for MAX_TOKENS and CONTEXT_LENGTH to ensure they are positive integers.
    # TODO: Add validation for GIT_AUTHOR_NAME, GIT_AUTHOR_EMAIL, GIT_COMMITTER_NAME, GIT_COMMITTER_EMAIL to ensure they are valid strings.
    # TODO: Add validation for OLLAMA_KEEP_ALIVE, OLLAMA_NUM_PARALLEL, and OLLAMA_MAX_LOADED_MODELS to ensure they are non-negative integers.
    # TODO: Add validation for OLLAMA_MODEL to ensure it is a valid model name.

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # Uncomment when secure
        # extra="ignore"
    )
