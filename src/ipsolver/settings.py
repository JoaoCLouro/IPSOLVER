from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Setting(BaseSettings):
    """
    A class to validate environment variables and provide default values for settings.

    Attributes:
        OLLAMA_MODEL (str): The model name for Ollama, default is "qwen3:1.7b".
        MAX_TOKENS (int): The maximum number of tokens for the model, default is 16384.
        CONTEX_LENGTH (int): The context length for the model, default is 16384.
        MAX_RAM (int): The maximum RAM for the model, default is 10.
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
    MAX_RAM: int = 10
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

    @field_validator("MAX_RAM")
    @classmethod
    def check_ram_usage(cls, v: int) -> int:
        """
        Check if the MAX_RAM is a positive integer.

        Raises:
            ValueError: If MAX_RAM is not a positive integer.
        """
        if v <= 0:
            raise ValueError(f"MAX_RAM must be a positive integer: {v}")
        return v

    @field_validator("MAX_TOKENS", "CONTEXT_LENGTH")
    @classmethod
    def check_tokens_context_ram(cls, v: int) -> int:
        """
        Check if the MAX_TOKENS and CONTEXT_LENGTH are positive integers.

        Raises:
            ValueError: If any of the values are not positive integers.
        """
        if v <= 0:
            raise ValueError(f"Value must be a positive integer: {v}")
        # Return the value if it is greater than or equal to MAX_RAM, otherwise return MAX_RAM
        return max(v, cls.MAX_RAM * 1024)

    @field_validator(
        "GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITER_NAME", "GIT_COMMITER_EMAIL"
    )
    @classmethod
    def check_git_credentials(cls, v: str) -> str:
        """
        Check if the Git credentials are valid.

        Raises:
            ValueError: If any of the Git credentials are invalid.
        """
        if not v:
            raise Warning(
                f"Git credential {v} is not set. Please set it in the environment variables."
            )
        else:
            # TODO: Add validation for the account credentials
            return v

    # TODO: Add validation for OLLAMA_KEEP_ALIVE, OLLAMA_NUM_PARALLEL, and OLLAMA_MAX_LOADED_MODELS to ensure they are non-negative integers.

    @field_validator(
        "OLLAMA_KEEP_ALIVE", "OLLAMA_NUM_PARALLEL", "OLLAMA_MAX_LOADED_MODELS"
    )
    @classmethod
    def check_ollama_settings(cls, v: int):
        """
        Check if the Ollama settings are valid.

        Raises:
            ValueError: If any of the Ollama settings are invalid.
        """
        if (
            v < -1
            and v is not cls.OLLAMA_NUM_PARALLEL
            and v is not cls.OLLAMA_MAX_LOADED_MODELS
        ):
            raise ValueError(
                f"OLLAMA_KEEP_ALIVE must be -1 or a non-negative integer: {v}"
            )
        elif v < 0 and (
            v is cls.OLLAMA_NUM_PARALLEL or v is cls.OLLAMA_MAX_LOADED_MODELS
        ):
            raise ValueError(
                f"OLLAMA_NUM_PARALLEL and OLLAMA_MAX_LOADED_MODELS must be non-negative integers: {v}"
            )
        return v

    # TODO: Add validation for OLLAMA_MODEL to ensure it is a valid model name.
    @field_validator("OLLAMA_MODEL")
    @classmethod
    def check_ollama_model(cls, v: str) -> str:
        """
        Check if the Ollama model name is valid.

        Raises:
            ValueError: If the Ollama model name is invalid.
        """
        if not v:
            raise ValueError(f"OLLAMA_MODEL must be a valid model name: {v}")

        from ollama import Client as Ollama

        ollama_client = Ollama()
        available_models = ollama_client.list().models
        ollama_client.close()

        if v not in available_models:
            raise ValueError(
                f"OLLAMA_MODEL '{v}' is not available. Available models: {available_models}"
            )
        return v

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # Uncomment when secure
        # extra="ignore"
    )
