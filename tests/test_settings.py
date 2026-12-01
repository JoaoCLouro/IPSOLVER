from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from ipsolver.settings import Settings


@pytest.fixture
def valid_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Populate Git env vars so tests not focused on Git warnings stay clean."""
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Alice")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "alice@example.com")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Alice")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "alice@example.com")


def test_defaults_load_with_git_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "OLLAMA_MODEL",
        "MAX_RAM",
        "MAX_TOKENS",
        "CONTEXT_LENGTH",
        "OLLAMA_KEEP_ALIVE",
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
    ):
        monkeypatch.delenv(var, raising=False)

    with pytest.warns(UserWarning, match="GIT_AUTHOR_NAME is not set"):
        cfg = Settings(_env_file=None)

    assert cfg.OLLAMA_MODEL == "qwen3:1.7b"
    assert cfg.MAX_RAM == 10
    # Use 10240 here instead if you lowered MAX_TOKENS / CONTEXT_LENGTH defaults below 10240
    assert cfg.MAX_TOKENS == 16384
    assert cfg.CONTEXT_LENGTH == 16384
    assert cfg.OLLAMA_KEEP_ALIVE == -1


def test_secret_fields_are_masked(
    monkeypatch: pytest.MonkeyPatch, valid_git_env: None
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret-123")
    monkeypatch.setenv("GIT_PASSWORD", "ghp_supersecret")

    cfg = Settings(_env_file=None)

    assert "sk-or-secret-123" not in repr(cfg)
    assert "ghp_supersecret" not in repr(cfg)
    assert cfg.OPENROUTER_API_KEY.get_secret_value() == "sk-or-secret-123"
    assert cfg.GIT_PASSWORD.get_secret_value() == "ghp_supersecret"


@pytest.mark.parametrize(
    "field_name",
    ["OLLAMA_LOCAL_URL", "SANDBOX_LOCAL_URL", "OLLAMA_HOST"],
)
@pytest.mark.parametrize(
    "bad_url",
    ["localhost:11434", "0.0.0.0", "ftp://ollama:11434", "http://", "not-a-url"],
)
def test_invalid_urls_raise_validation_error(
    monkeypatch: pytest.MonkeyPatch,
    valid_git_env: None,
    field_name: str,
    bad_url: str,
) -> None:
    monkeypatch.setenv(field_name, bad_url)

    with pytest.raises(ValidationError, match="Invalid HTTP\\(S\\) URL"):
        Settings(_env_file=None)


def test_token_floor_respects_custom_max_ram(
    monkeypatch: pytest.MonkeyPatch, valid_git_env: None
) -> None:
    monkeypatch.setenv("MAX_RAM", "32")
    monkeypatch.setenv("MAX_TOKENS", "4096")
    monkeypatch.setenv("CONTEXT_LENGTH", "8192")

    cfg = Settings(_env_file=None)

    # 32 * 1024 = 32768 overrides the smaller configured token values
    assert cfg.MAX_TOKENS == 32768
    assert cfg.CONTEXT_LENGTH == 32768


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("MAX_RAM", "0"),
        ("MAX_RAM", "-4"),
        ("MAX_TOKENS", "0"),
        ("CONTEXT_LENGTH", "-10"),
        ("OLLAMA_KEEP_ALIVE", "-2"),
        ("OLLAMA_NUM_PARALLEL", "0"),
        ("OLLAMA_MAX_LOADED_MODELS", "0"),
        ("OLLAMA_MODEL", ""),
    ],
)
def test_numeric_and_empty_bounds(
    monkeypatch: pytest.MonkeyPatch,
    valid_git_env: None,
    field_name: str,
    bad_value: str,
) -> None:
    monkeypatch.setenv(field_name, bad_value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@patch("ipsolver.settings.OllamaClient")
def test_verify_ollama_model_success(
    mock_client_cls: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    valid_git_env: None,
) -> None:
    monkeypatch.setenv("OLLAMA_LOCAL_URL", "http://custom-host:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "deepseek-r1:8b")

    mock_instance = mock_client_cls.return_value
    mock_instance.list.return_value = SimpleNamespace(
        models=[
            SimpleNamespace(model="qwen3:1.7b"),
            SimpleNamespace(model="deepseek-r1:8b"),
        ]
    )

    cfg = Settings(_env_file=None)
    cfg.verify_ollama_model()

    mock_client_cls.assert_called_once_with(host="http://custom-host:11434")
    mock_instance.close.assert_called_once()


@patch("ipsolver.settings.OllamaClient")
def test_verify_ollama_model_missing_raises(
    mock_client_cls: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    valid_git_env: None,
) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:latest")

    mock_instance = mock_client_cls.return_value
    mock_instance.list.return_value = SimpleNamespace(
        models=[SimpleNamespace(model="qwen3:1.7b")]
    )

    cfg = Settings(_env_file=None)

    with pytest.raises(ValueError, match="not available"):
        cfg.verify_ollama_model()


# ---------------------------------------------------------------------------
# Additional coverage
# ---------------------------------------------------------------------------


def test_no_git_warning_when_credentials_set(valid_git_env: None) -> None:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Settings(_env_file=None)


def test_cloud_mode_requires_api_key(
    monkeypatch: pytest.MonkeyPatch, valid_git_env: None
) -> None:
    monkeypatch.setenv("MODE", "cloud")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="OPENROUTER_API_KEY"):
        Settings(_env_file=None)


def test_cloud_mode_with_api_key_loads(
    monkeypatch: pytest.MonkeyPatch, valid_git_env: None
) -> None:
    monkeypatch.setenv("MODE", "cloud")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")

    assert Settings(_env_file=None).MODE == "cloud"


def test_token_floor_warns_when_overriding(
    monkeypatch: pytest.MonkeyPatch, valid_git_env: None
) -> None:
    monkeypatch.setenv("MAX_TOKENS", "4096")

    with pytest.warns(UserWarning, match="MAX_TOKENS=4096 is below the floor"):
        Settings(_env_file=None)


@patch("ipsolver.settings.OllamaClient")
def test_verify_ollama_untagged_matches_latest(
    mock_client_cls: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    valid_git_env: None,
) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2")
    mock_client_cls.return_value.list.return_value = SimpleNamespace(
        models=[SimpleNamespace(model="llama3.2:latest")]
    )

    Settings(_env_file=None).verify_ollama_model()


@patch("ipsolver.settings.OllamaClient")
def test_verify_ollama_closes_client_on_error(
    mock_client_cls: MagicMock, valid_git_env: None
) -> None:
    mock_instance = mock_client_cls.return_value
    mock_instance.list.side_effect = ConnectionError("down")

    with pytest.raises(ConnectionError):
        Settings(_env_file=None).verify_ollama_model()
    mock_instance.close.assert_called_once()


def _openrouter_response(ids: list[str]) -> MagicMock:
    resp = MagicMock()
    resp.json.return_value = {"data": [{"id": i} for i in ids]}
    return resp


@patch("ipsolver.settings.httpx.get")
def test_verify_openrouter_success(
    mock_get: MagicMock, monkeypatch: pytest.MonkeyPatch, valid_git_env: None
) -> None:
    monkeypatch.setenv("OPENROUTER_MODEL", "vendor/model:free")
    mock_get.return_value = _openrouter_response(["vendor/model:free", "other/x"])

    Settings(_env_file=None).verify_openrouter_model()

    assert mock_get.call_args.args[0] == "https://openrouter.ai/api/v1/models"
    assert "timeout" in mock_get.call_args.kwargs


@patch("ipsolver.settings.httpx.get")
def test_verify_openrouter_missing_model(
    mock_get: MagicMock, monkeypatch: pytest.MonkeyPatch, valid_git_env: None
) -> None:
    monkeypatch.setenv("OPENROUTER_MODEL", "vendor/missing")
    mock_get.return_value = _openrouter_response(["other/x"])

    with pytest.raises(ValueError, match="not available"):
        Settings(_env_file=None).verify_openrouter_model()


@patch("ipsolver.settings.httpx.get")
def test_verify_openrouter_http_error(mock_get: MagicMock, valid_git_env: None) -> None:
    import httpx

    mock_get.side_effect = httpx.ConnectError("boom")

    with pytest.raises(ValueError, match="Failed to fetch"):
        Settings(_env_file=None).verify_openrouter_model()


@patch("ipsolver.settings.Settings.verify_openrouter_model")
@patch("ipsolver.settings.Settings.verify_ollama_model")
@pytest.mark.parametrize(
    ("mode", "ollama_calls", "or_calls"), [("local", 1, 0), ("cloud", 0, 1)]
)
def test_verify_model_available_dispatches_by_mode(
    mock_ollama: MagicMock,
    mock_or: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    valid_git_env: None,
    mode: str,
    ollama_calls: int,
    or_calls: int,
) -> None:
    monkeypatch.setenv("MODE", mode)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")

    Settings(_env_file=None).verify_model_available()

    assert mock_ollama.call_count == ollama_calls
    assert mock_or.call_count == or_calls
