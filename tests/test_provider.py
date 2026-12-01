# pyright: reportPrivateUsage=false
"""Tests for Provider.query: what is sent to Ollama, how its reply is mapped, and
how each failure becomes a status code.

Most tests use a fake client, so no Ollama or Docker is needed. The last section
uses the real ollama client against local sockets, to check that the except
clauses match what the library really raises.
"""

import json
import socket
import threading
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import httpx
import pytest
from ollama import ChatResponse, Client, ResponseError
from ollama import Message as OllamaMessage

from ipsolver.l1_connection_shell.provider import (
    Message,
    MessageRole,
    Provider,
    ProviderType,
    QueryResult,
    ToolCall,
)

# =========================
# Fakes and builders
# =========================


class FakeCompressor:
    """Stands in for llmlingua.PromptCompressor without loading ML weights."""

    def __init__(self, compressed_output: str = "compressed prompt") -> None:
        self.compressed_output = compressed_output
        self.compress_calls: list[dict[str, Any]] = []

    def get_token_length(self, text: str) -> int:
        # Deterministic approximation: 1 token per whitespace-separated word
        return len(text.split())

    def compress_prompt(
        self,
        context: list[str],
        instruction: str = "",
        target_token: int = 200,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.compress_calls.append(
            {
                "context": context,
                "instruction": instruction,
                "target_token": target_token,
                **kwargs,
            }
        )
        return {"compressed_prompt": self.compressed_output}


class FakeClient:
    """Stands in for ollama.Client: records every chat() call, then replies or raises."""

    def __init__(
        self, response: ChatResponse | None = None, error: Exception | None = None
    ) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> ChatResponse | Iterator[ChatResponse]:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return iter([self.response]) if kwargs.get("stream") else self.response


def reply(
    content: str | None = "",
    *,
    thinking: str | None = None,
    tool_calls: Sequence[tuple[str, dict[str, Any]]] = (),
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    done_reason: str | None = None,
) -> ChatResponse:
    """Builds a real ollama ChatResponse, so a library rename breaks the test."""
    calls = [
        OllamaMessage.ToolCall(
            function=OllamaMessage.ToolCall.Function(name=name, arguments=args)
        )
        for name, args in tool_calls
    ]
    return ChatResponse(
        model="test",
        message=OllamaMessage(
            role="assistant",
            content=content,
            thinking=thinking,
            tool_calls=calls or None,
        ),
        prompt_eval_count=prompt_tokens,
        eval_count=completion_tokens,
        done_reason=done_reason,
    )


ProviderFactory = Callable[[Any], Provider]


@pytest.fixture
def fake_compressor() -> FakeCompressor:
    return FakeCompressor()


@pytest.fixture
def make_provider(fake_compressor: FakeCompressor) -> ProviderFactory:
    def build(client: Any) -> Provider:
        provider = Provider(
            ProviderType.OLLAMA, dry_run=True
        )  # dry_run: no docker calls
        provider._client = client  # type: ignore[assignment]
        provider.__dict__["compressor"] = (
            fake_compressor  # works for both attribute and @cached_property
        )
        return provider

    return build


def ask(
    provider: Provider,
    messages: list[Message] | None = None,
    tools: list[dict[str, object]] | None = None,
) -> QueryResult:
    return provider.query(
        messages if messages is not None else [Message(MessageRole.USER, "hi")],
        tools or [],
    )


def sent(client: FakeClient) -> dict[str, Any]:
    """The keyword arguments of the single chat() call."""
    assert len(client.calls) == 1
    return client.calls[0]


# =========================
# What is sent to Ollama
# =========================


@pytest.mark.parametrize(
    "role, wire",
    [
        pytest.param(MessageRole.HARNESS, "assistant", id="harness"),
        pytest.param(MessageRole.SANDBOX, "tool", id="sandbox"),
        pytest.param(MessageRole.SYSTEM, "system", id="system"),
        pytest.param(MessageRole.USER, "user", id="user"),
    ],
)
def test_each_role_is_sent_as_the_role_ollama_understands(
    make_provider: ProviderFactory, role: MessageRole, wire: str
):
    client = FakeClient(reply("ok"))

    ask(make_provider(client), [Message(role, "text")])

    assert sent(client)["messages"][0]["role"] == wire


def test_content_is_sent_unchanged(make_provider: ProviderFactory):
    client = FakeClient(reply("ok"))
    text = "  keep\nthis ação  "

    ask(
        make_provider(client),
        [Message(MessageRole.USER, text), Message(MessageRole.USER, "")],
    )

    contents = [m["content"] for m in sent(client)["messages"]]
    assert contents == [text, ""]


def test_a_plain_message_has_no_tool_fields(make_provider: ProviderFactory):
    client = FakeClient(reply("ok"))

    ask(make_provider(client), [Message(MessageRole.USER, "hi")])

    assert sent(client)["messages"] == [{"role": "user", "content": "hi"}]


def test_tool_calls_are_sent_in_ollamas_shape(make_provider: ProviderFactory):
    client = FakeClient(reply("ok"))
    call = ToolCall("run_command", {"command": "ls", "timeout": 5})

    ask(make_provider(client), [Message(MessageRole.HARNESS, "", tool_calls=(call,))])

    assert sent(client)["messages"] == [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "run_command",
                        "arguments": {"command": "ls", "timeout": 5},
                    }
                }
            ],
        }
    ]


def test_tool_name_is_sent_on_tool_results(make_provider: ProviderFactory):
    client = FakeClient(reply("ok"))

    ask(
        make_provider(client),
        [Message(MessageRole.SANDBOX, "exit code 0", tool_name="run_command")],
    )

    assert sent(client)["messages"] == [
        {"role": "tool", "content": "exit code 0", "tool_name": "run_command"}
    ]


def test_a_conversation_keeps_its_order(make_provider: ProviderFactory):
    client = FakeClient(reply("ok"))
    call = ToolCall("run_command", {"command": "pytest"})
    conversation = [
        Message(MessageRole.SYSTEM, "you are a coding assistant"),
        Message(MessageRole.USER, "run the tests"),
        Message(MessageRole.HARNESS, "", tool_calls=(call,)),
        Message(MessageRole.SANDBOX, "2 passed", tool_name="run_command"),
    ]

    ask(make_provider(client), conversation)

    roles = [m["role"] for m in sent(client)["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]


def test_an_empty_conversation_sends_an_empty_list(make_provider: ProviderFactory):
    client = FakeClient(reply("ok"))

    make_provider(client).query([], [])

    assert sent(client)["messages"] == []


def test_the_model_and_request_mode_are_sent(make_provider: ProviderFactory):
    client = FakeClient(reply("ok"))
    provider = make_provider(client)

    ask(provider)

    assert sent(client)["model"] == provider.model
    assert sent(client)["stream"] is True


def test_no_tools_are_sent_as_none_not_an_empty_list(make_provider: ProviderFactory):
    client = FakeClient(reply("ok"))

    ask(make_provider(client), tools=[])

    assert sent(client)["tools"] is None


def test_tool_schemas_are_passed_through(make_provider: ProviderFactory):
    client = FakeClient(reply("ok"))
    schemas: list[dict[str, object]] = [{"type": "function", "function": {"name": "t"}}]

    ask(make_provider(client), tools=schemas)

    assert sent(client)["tools"] == schemas


def test_one_query_makes_exactly_one_request_even_when_tools_are_requested(
    make_provider: ProviderFactory,
):
    # Running the tools and asking again is the agent loop's job, not query()'s
    client = FakeClient(reply("", tool_calls=[("run_command", {"command": "ls"})]))

    ask(make_provider(client))

    assert len(client.calls) == 1


# =========================
# Prompt synthesis / compression
# =========================


def test_short_prompt_is_not_compressed(
    make_provider: ProviderFactory,
    fake_compressor: FakeCompressor,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("MAX_TOKENS", "10")
    monkeypatch.setenv("CONTEXT_LENGTH", "10")
    client = FakeClient(reply("ok"))

    ask(make_provider(client), [Message(MessageRole.USER, "five words in this prompt")])

    assert fake_compressor.compress_calls == []
    assert sent(client)["messages"][-1]["content"] == "five words in this prompt"


def test_invalid_token_env_vars_fall_back_to_default_limit(
    make_provider: ProviderFactory,
    fake_compressor: FakeCompressor,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("MAX_TOKENS", "not_an_int")
    monkeypatch.setenv("CONTEXT_LENGTH", "invalid")
    client = FakeClient(reply("ok"))

    ask(make_provider(client), [Message(MessageRole.USER, "short prompt")])

    assert fake_compressor.compress_calls == []
    assert sent(client)["messages"][-1]["content"] == "short prompt"


# =========================
# How the reply is mapped
# =========================


def test_the_reply_text_comes_back_as_a_harness_message(make_provider: ProviderFactory):
    result = ask(make_provider(FakeClient(reply("hello"))))

    assert result.err is None
    assert result.result is not None
    assert result.result.role is MessageRole.HARNESS
    assert result.result.content == "hello"


def test_missing_content_becomes_an_empty_string(make_provider: ProviderFactory):
    result = ask(make_provider(FakeClient(reply(None))))

    assert result.result is not None
    assert result.result.content == ""


def test_tool_calls_become_tool_call_objects_with_plain_dict_arguments(
    make_provider: ProviderFactory,
):
    response = reply("", tool_calls=[("run_command", {"command": "ls", "timeout": 5})])

    result = ask(make_provider(FakeClient(response)))

    assert result.result is not None
    assert result.result.tool_calls == (
        ToolCall("run_command", {"command": "ls", "timeout": 5}),
    )
    assert type(result.result.tool_calls[0].arguments) is dict


def test_several_tool_calls_keep_their_order(make_provider: ProviderFactory):
    response = reply("", tool_calls=[("a", {}), ("b", {"x": 1}), ("a", {})])

    result = ask(make_provider(FakeClient(response)))

    assert result.result is not None
    assert [c.name for c in result.result.tool_calls] == ["a", "b", "a"]


def test_a_reply_without_tool_calls_has_an_empty_tuple(make_provider: ProviderFactory):
    result = ask(make_provider(FakeClient(reply("just text"))))

    assert result.result is not None
    assert result.result.tool_calls == ()


def test_thinking_is_passed_on_and_kept_out_of_the_message(
    make_provider: ProviderFactory,
):
    result = ask(make_provider(FakeClient(reply("answer", thinking="let me think"))))

    assert result.thinking == "let me think"
    assert result.result is not None
    assert "let me think" not in result.result.content


def test_token_counts_and_finish_reason_are_passed_on(make_provider: ProviderFactory):
    response = reply("x", prompt_tokens=120, completion_tokens=30, done_reason="length")

    result = ask(make_provider(FakeClient(response)))

    assert result.prompt_tokens == 120
    assert result.completion_tokens == 30
    assert result.finish_reason == "length"  # the loop treats this as "cut off"


def test_missing_counts_and_finish_reason_get_defaults(make_provider: ProviderFactory):
    result = ask(make_provider(FakeClient(reply("x"))))

    assert result.prompt_tokens == 0
    assert result.completion_tokens == 0
    assert result.finish_reason == "unknown"


# =========================
# How failures map to codes
# =========================


@pytest.mark.parametrize("status", [400, 404, 500, 503])
def test_a_response_error_keeps_its_status_and_message(
    make_provider: ProviderFactory, status: int
):
    client = FakeClient(error=ResponseError("model 'x' not found", status_code=status))

    result = ask(make_provider(client))

    assert result.result is None
    assert result.err is not None
    assert result.err.error_code == status
    assert result.err.reason == "model 'x' not found"


def test_a_response_error_without_a_status_becomes_a_500(
    make_provider: ProviderFactory,
):
    # the ollama library uses -1 when it has no real status code
    result = ask(make_provider(FakeClient(error=ResponseError("boom"))))

    assert result.err is not None
    assert result.err.error_code == 500


def test_a_timeout_becomes_a_504(make_provider: ProviderFactory):
    result = ask(make_provider(FakeClient(error=httpx.ReadTimeout("slow"))))

    assert result.result is None
    assert result.err is not None
    assert result.err.error_code == 504
    assert "timed out" in result.err.reason


def test_a_connection_error_becomes_a_503_with_its_message(
    make_provider: ProviderFactory,
):
    result = ask(make_provider(FakeClient(error=ConnectionError("cannot reach it"))))

    assert result.err is not None
    assert result.err.error_code == 503
    assert "cannot reach it" in result.err.reason


def test_a_provider_without_a_client_answers_503_and_sends_nothing():
    provider = Provider(
        ProviderType.OPENROUTER, dry_run=True
    )  # no client is created for cloud

    result = ask(provider)

    assert result.err is not None
    assert result.err.error_code == 503
    assert "No client" in result.err.reason


def test_an_unexpected_exception_is_not_swallowed(make_provider: ProviderFactory):
    # A bug in our own code must show up as a traceback, not as a fake backend error
    with pytest.raises(RuntimeError, match="bug"):
        ask(make_provider(FakeClient(error=RuntimeError("bug"))))


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(httpx.ReadError("connection reset"), id="read-error"),
        pytest.param(httpx.RemoteProtocolError("disconnected"), id="protocol-error"),
    ],
)
def test_a_server_that_drops_the_connection_becomes_a_503(
    make_provider: ProviderFactory, error: Exception
):
    result = ask(make_provider(FakeClient(error=error)))

    assert result.err is not None
    assert result.err.error_code == 503


# ====================================================
# The real ollama client, against local sockets
# ====================================================
# These check that the except clauses match what the library really raises.


def real_client_provider(port: int, timeout: float) -> Provider:
    provider = Provider(ProviderType.OLLAMA, dry_run=True)
    provider._client = Client(host=f"http://127.0.0.1:{port}", timeout=timeout)
    provider.__dict__["compressor"] = FakeCompressor()
    return provider


@pytest.fixture
def closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]  # released again: nothing listens there


@pytest.fixture
def silent_server() -> Iterator[int]:
    # Accepts connections at the OS level but never answers
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(5)
    yield sock.getsockname()[1]
    sock.close()


@pytest.fixture
def dropping_server() -> Iterator[int]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(5)

    def serve() -> None:
        while True:
            try:
                connection, _ = sock.accept()
            except OSError:
                return
            connection.close()  # hang up without answering

    threading.Thread(target=serve, daemon=True).start()
    yield sock.getsockname()[1]
    sock.close()


def test_real_client_with_nothing_listening_gives_503(closed_port: int):
    result = ask(real_client_provider(closed_port, timeout=2))

    assert result.err is not None
    assert result.err.error_code == 503


def test_real_client_against_a_silent_server_gives_504(silent_server: int):
    result = ask(real_client_provider(silent_server, timeout=0.5))

    assert result.err is not None
    assert result.err.error_code == 504


def test_real_client_against_a_server_that_hangs_up_gives_503(dropping_server: int):
    result = ask(real_client_provider(dropping_server, timeout=2))

    assert result.err is not None
    assert result.err.error_code == 503


# ====================================================
# Cloud Mode / OpenRouter Tests
# ====================================================


class FakeOpenRouterTransport(httpx.BaseTransport):
    """Fakes HTTP responses for OpenRouter client tests."""

    def __init__(self, handler: Callable[[httpx.Request], httpx.Response]) -> None:
        self.handler = handler
        self.requests: list[httpx.Request] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.handler(request)


def make_cloud_provider(
    handler: Callable[[httpx.Request], httpx.Response], monkeypatch: pytest.MonkeyPatch
) -> tuple[Provider, FakeOpenRouterTransport]:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-123")
    transport = FakeOpenRouterTransport(handler)
    provider = Provider(
        ProviderType.OPENROUTER, model="anthropic/claude-3.5-sonnet", dry_run=True
    )
    provider._client = httpx.Client(
        base_url="https://openrouter.ai/api/v1",
        transport=transport,
        headers={"Authorization": "Bearer test-key-123"},
    )
    provider.__dict__["compressor"] = FakeCompressor()
    return provider, transport


def test_cloud_provider_requires_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(Exception) as exc_info:
        Provider(ProviderType.OPENROUTER, dry_run=False)
    assert "OPENROUTER_API_KEY is not set" in str(exc_info.value)


def test_cloud_query_sends_correct_payload_and_headers(monkeypatch: pytest.MonkeyPatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer test-key-123"
        data = json.loads(request.content)
        assert data["model"] == "anthropic/claude-3.5-sonnet"
        assert len(data["messages"]) == 1
        assert data["messages"][0]["role"] == "user"
        assert data["messages"][0]["content"] == "hello cloud"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "hello back"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    provider, _ = make_cloud_provider(handler, monkeypatch)
    result = provider.query([Message(MessageRole.USER, "hello cloud")], [])

    assert result.err is None
    assert result.result is not None
    assert result.result.content == "hello back"
    assert result.prompt_tokens == 10
    assert result.completion_tokens == 5
    assert result.finish_reason == "stop"


def test_cloud_query_handles_tool_calls(monkeypatch: pytest.MonkeyPatch):
    def handler(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        # Verify tool payload conversion for OpenRouter
        assert "tools" in data
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "calculator",
                                        "arguments": '{"x": 2}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 15, "completion_tokens": 8},
            },
        )

    provider, _ = make_cloud_provider(handler, monkeypatch)
    schemas = [{"type": "function", "function": {"name": "calculator"}}]
    result = provider.query([Message(MessageRole.USER, "calc 2")], schemas)

    assert result.err is None
    assert result.result is not None
    assert result.result.tool_calls == (
        ToolCall(name="calculator", arguments={"x": 2}, id="call_1"),
    )


def test_cloud_query_handles_http_errors(monkeypatch: pytest.MonkeyPatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401, json={"error": {"message": "Invalid API key", "code": 401}}
        )

    provider, _ = make_cloud_provider(handler, monkeypatch)
    result = provider.query([Message(MessageRole.USER, "hi")], [])

    assert result.err is not None
    assert result.err.error_code == 401
    assert "Invalid API key" in result.err.reason
