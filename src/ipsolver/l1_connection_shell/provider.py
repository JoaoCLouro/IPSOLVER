import enum
import json
import logging
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http import HTTPStatus
from http import client as HTTPClient
from typing import Any, cast

logger = logging.getLogger(__name__)

import httpx
from ollama import ChatResponse, Client, ResponseError

from ipsolver.defaults import OLLAMA_LOCAL_URL, OPENROUTER_URL, SANDBOX_LOCAL_URL

"""
    A module for managing connections to different types of services.
    Provides classes and methods to establish connections, send requests, and handle responses
    for both local and cloud-based services as well as a sandbox environment.
    The module includes error handling and result unwrapping for query responses.
"""


LOCAL_ALIASES = ["ollama", "local"]
CLOUD_ALIASES = ["openrouter", "cloud"]


class ProviderType(enum.Enum):
    OLLAMA = "OLLAMA"
    OPENROUTER = "OPENROUTER"


class MessageRole(enum.Enum):
    HARNESS = 7869
    SANDBOX = 7868
    SYSTEM = "system"
    USER = "user"


# Role setters for ollama messages
WIRE_ROLE: dict[MessageRole, str] = {
    MessageRole.HARNESS: "assistant",
    MessageRole.SANDBOX: "tool",
    MessageRole.SYSTEM: "system",
    MessageRole.USER: "user",
}


@dataclass(frozen=True, slots=True)
class ToolCall:
    """
    A class representing a tool call in the query.

    Attributes:
        name (str): The name of the tool.
        arguments (dict[str, object]): The arguments for the tool call.
    """

    name: str
    arguments: dict[str, object]
    id: str = ""  # needed for openrouter, optional ollama placeholder


class Message:
    """
    A class representing a message to be sent in a query.

    Attributes:
        content (str): The content of the message.
        role (MessageRole): The role of the message sender.
        tool_calls (tuple[ToolCall, ...]): A tuple of tool calls associated with the message.
        tool_name (str | None): The name of the tool associated with the message, if any.


    Message Structure:
        Harness -> OLLAMA:
            {
                "role": "assistant",
                "content": request/prompt text,
                "tool_calls": [ # optional, only present if the model requests a tool call
                    {
                        "function": {
                            "name": "tool_name",
                            "arguments": {"arg1": "value1", "arg2": "value2"}
                        }
                    }
                ]
            }
        OLLAMA -> Harness:
            {
                "role": "assistant",
                "content": response text,
                "tool_calls": [ # empty if no tool calls were requested
                    {
                        "function": {
                            "name": "tool_name",
                            "arguments": {"arg1": "value1", "arg2": "value2"}
                        }
                    }
                ]
            }
        Harness -> SANDBOX:
            {
                "name": "tool_name",
                "arguments": "Tool arguments",
            }

        SANDBOX -> Harness:
            {
                "role": "tool",
                "content": "Tool execution result",
                "tool_name": "tool_name"
            }
    """

    def __init__(
        self,
        role: MessageRole,
        content: str,
        tool_calls: tuple[ToolCall, ...] = (),
        tool_name: str | None = None,
        finish_reason: str = "",
    ):
        self.role: MessageRole = role
        self.content: str = content
        self.tool_calls: tuple[ToolCall, ...] = (
            tool_calls  # on the model's tool requests
        )
        self.tool_name: str | None = (
            tool_name  # on SANDBOX messages carrying a tool result
        )
        self.finish_reason: str = (
            finish_reason  # on the model's final response; "" means not finished yet
        )

    def __str__(self):
        return self.content


class QueryError(Exception):
    """
    Custom exception class for handling query errors.

    API:
        - __init__(error_code: int, reason: str): Initializes the error with a specific error code and reason.
        - is_client_error() -> bool: Checks if the error is a client-side error (HTTP status code 4xx).
        - is_server_error() -> bool: Checks if the error is a server-side error (HTTP status code 5xx).
    """

    def __init__(self, error_code: int, reason: str):
        self.error_code = error_code
        self.reason = reason
        # super() enables raising the exception with the custom message
        super().__init__(f"QueryError {error_code}: {reason}")

    def is_client_error(self) -> bool:
        """
        Checks if the error is a client-side error (HTTP status code 4xx).

        Returns:
            bool: True if the error is a client-side error, False otherwise.
        """
        return 400 <= self.error_code < 500

    def is_server_error(self) -> bool:
        """
        Checks if the error is a server-side error (HTTP status code 5xx).

        Returns:
            bool: True if the error is a server-side error, False otherwise.
        """
        return 500 <= self.error_code < 600


class QueryResult:
    """
    A class representing the result of a query.

    Attributes:
        result (str): The result of the query.
        error (int): The error that occurred during the query
        reason (str): The reason for the error, if any.
        role (MessageRole): The role of the message sender.
        tool_calls (tuple[ToolCall, ...]): A tuple of tool calls associated with the message.
        thinking (str | None): The thinking process of the message, if any.
        prompt_tokens (int): The number of tokens in the prompt.
        completion_tokens (int): The number of tokens in the completion.
        finish_reason (str): The reason for finishing the query.

    API:
        - unwrap_or_else(fn: Callable[[QueryError], Message]) -> Message: Unwraps the result or applies a function to the error.
        - map_err(func: Callable[[QueryError], QueryError]) -> QueryResult: Applies a function to the error and returns a new QueryResult.
    """

    def __init__(
        self,
        result: str,
        error: int,
        reason: str,
        role: MessageRole = MessageRole.SYSTEM,
        tool_calls: tuple[ToolCall, ...] = (),
        thinking: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        finish_reason: str = "",
    ):
        self.err = QueryError(error, reason) if error != HTTPStatus.OK.value else None
        self.result = (
            Message(role, result, tool_calls=tool_calls, finish_reason=finish_reason)
            if self.err is None
            else None
        )
        self.thinking = thinking
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.finish_reason = finish_reason

    def unwrap_or_else(self, fn: Callable[[QueryError], Message]) -> Message:
        """
        Unwraps the QueryResult, returning the result if no error occurred, or applies a function to the error and returns the result.

        Args:
            fn (callable): A function that takes a QueryError and returns a Message.
        Returns:
            Message: The result of the query if no error occurred, or the result of applying the function to the error.
        """
        if self.err is not None:
            return fn(self.err)
        assert self.result is not None
        return self.result

    def map_err(self, func: Callable[[QueryError], Any]) -> Any:
        """
        Applies a function to the error of the query if an error occurred.

        Args:
            func (callable): A function to apply to the error.

        Returns:
            Any: The result of applying the function to the error, or the QueryResult itself if no error occurred.
        """
        if self.err is None:
            return self
        return func(self.err)


class Provider:
    """
    A class to manage connections to different types of services (local or cloud) and send queries.

    Attributes:
        provider (ProviderType): Type of provider in use (OLLAMA, OPENROUTER).
        model (str): The model to use for the connection.
        _client (Client): The client used to communicate with the LLM.

    API:
        query(url: str, message: Message) -> QueryResult: Sends a query to the service and returns the result.
        destroy() -> None: Closes the connection and cleans up resources.
    """

    def __init__(
        self,
        provider: ProviderType = ProviderType.OLLAMA,
        model: str = os.getenv("OLLAMA_MODEL", "qwen3:1.7b"),
        dry_run: bool = False,
    ):
        """
        Initializes the Provider with the specified connection type.

        Args:
            provider (ProviderType): Type of provider in use (OLLAMA, OPENROUTER).
            model (str): The model to use for the connection.
            dry_run (bool): If True, does not establish a connection (used for testing).
        """

        self.provider = provider
        self._client: Client | httpx.Client | None
        if provider == ProviderType.OLLAMA:
            self.model = model
            self._client = Client(
                host=OLLAMA_LOCAL_URL,
                timeout=httpx.Timeout(300.0, connect=60.0, read=300.0, write=60.0),
            )

            # Load the model into memory using a load query to the Ollama client.
            # This is a blocking call that ensures the model is ready for use.
            if not dry_run:
                try:
                    self._client.generate(
                        model=model,
                        prompt="",
                        keep_alive=-1,
                        stream=True,
                    )
                except HTTPClient.HTTPException as e:
                    raise QueryError(
                        HTTPStatus.INTERNAL_SERVER_ERROR.value,
                        str(e),
                    ) from e
                except ResponseError as e:
                    raise QueryError(
                        e.status_code
                        if e.status_code > 0
                        else HTTPStatus.INTERNAL_SERVER_ERROR.value,
                        e.error,
                    ) from e
                except httpx.TimeoutException as e:
                    raise QueryError(
                        HTTPStatus.GATEWAY_TIMEOUT.value,
                        "Ollama load timed out.",
                    ) from e
                except httpx.TransportError as e:
                    raise QueryError(
                        HTTPStatus.SERVICE_UNAVAILABLE.value,
                        str(e),
                    ) from e
                except ConnectionError as e:
                    raise QueryError(
                        HTTPStatus.SERVICE_UNAVAILABLE.value,
                        str(e),
                    ) from e

        else:
            self.model = model
            self._client = None
            if not dry_run:
                key = os.getenv("OPENROUTER_API_KEY", "")
                if not key:
                    raise QueryError(
                        HTTPStatus.UNAUTHORIZED.value, "OPENROUTER_API_KEY is not set."
                    )
                self._client = httpx.Client(
                    base_url=OPENROUTER_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=httpx.Timeout(120.0, connect=30.0),
                )

    # ==========================
    # Public Query Functions
    # ==========================

    def query(
        self, messages: list[Message], tool_schemas: list[dict[str, object]]
    ) -> QueryResult:
        """
        Sends a query to the LLM provider.

        Args:
            messages (list[Message]): The messages to send.
            tool_schemas (list[dict]): The schemas of the tools available.

        Returns:
            QueryResult: The result of the query.
        """

        if self._client is None:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE, "No client established."
            )

        elif self.provider == ProviderType.OLLAMA:
            return self._query_ollama(messages, tool_schemas)
        elif self.provider == ProviderType.OPENROUTER:
            return self._query_openrouter(messages, tool_schemas)
        else:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE, "Unsupported provider."
            )

    # ==========================
    # Private Query Functions
    # ==========================

    def _query_ollama(
        self, messages: list[Message], tool_schemas: list[dict[str, object]]
    ) -> QueryResult:
        """
        Sends a query to the Ollama LLM provider.

        Args:
            messages (list[Message]): The messages to send.
            tool_schemas (list[dict]): The schemas of the tools available.

        Returns:
            QueryResult: The result of the query.
        """

        wire_messages = self._wire_messages(messages)

        import hashlib

        def _h(o: object) -> str:
            return hashlib.md5(
                json.dumps(o, sort_keys=True, default=str).encode()
            ).hexdigest()[:8]

        logger.debug(
            "tools %s msgs %s", _h(tool_schemas), [_h(m) for m in wire_messages]
        )

        # Use the Ollama client to send the message
        assert self._client is not None
        client = cast(
            Client, self._client
        )  # typechecker fix for mypy, no runtime effects

        try:
            stream: Iterator[ChatResponse] = client.chat(
                model=self.model,
                messages=wire_messages,
                tools=tool_schemas or None,
                stream=True,
                think=False,
                keep_alive=1,
            )

            # Collect the streamed response so it gets fully consumed and ready to be validated and returned.
            # This is necessary because the Ollama client streams the response in chunks.
            collector: list[ChatResponse] = list(stream)

        except ResponseError as e:
            status = (
                e.status_code
                if e.status_code > 0
                else HTTPStatus.INTERNAL_SERVER_ERROR.value
            )
            return QueryResult("", status, e.error, MessageRole.SYSTEM)
        except httpx.TimeoutException:
            return QueryResult(
                "",
                HTTPStatus.GATEWAY_TIMEOUT.value,
                "Ollama timed out.",
                MessageRole.SYSTEM,
            )

        except httpx.TransportError as e:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE.value, str(e), MessageRole.SYSTEM
            )

        except ConnectionError as e:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE.value, str(e), MessageRole.SYSTEM
            )

        if not collector:
            return QueryResult(
                "",
                HTTPStatus.SERVICE_UNAVAILABLE.value,
                "Empty response from Ollama.",
                MessageRole.SYSTEM,
            )

        final = collector[-1]
        return QueryResult(
            "".join(c.message.content or "" for c in collector),
            HTTPStatus.OK.value,
            "",
            MessageRole.HARNESS,
            tool_calls=tuple(
                ToolCall(tc.function.name, dict(tc.function.arguments))
                for c in collector
                for tc in (c.message.tool_calls or ())
            ),
            thinking="".join(c.message.thinking or "" for c in collector) or None,
            prompt_tokens=final.prompt_eval_count or 0,
            completion_tokens=final.eval_count or 0,
            finish_reason=final.done_reason or "unknown",
        )

    def _query_openrouter(
        self, messages: list[Message], tool_schemas: list[dict[str, object]]
    ) -> QueryResult:
        """
        Sends a query to the OpenRouter LLM provider.
        Chat completions endpoint is used.

        Args:
            messages (list[Message]): The messages to send.
            tool_schemas (list[dict]): The schemas of the tools available.

        Returns:
            QueryResult: The result of the query.
        """
        if self._client is None:
            return QueryResult(
                "",
                HTTPStatus.SERVICE_UNAVAILABLE.value,
                "No client established.",
                MessageRole.SYSTEM,
            )

        client = cast(httpx.Client, self._client)  # mypy only, no runtime effect
        wire_messages = self._wire_messages_openrouter(messages)

        logger.debug(
            "tools %s msgs %s",
            self._short_hash(tool_schemas),
            [self._short_hash(m) for m in wire_messages],
        )

        payload: dict[str, object] = {
            "model": self.model,
            "messages": wire_messages,
            "stream": False,
        }
        if tool_schemas:
            payload["tools"] = tool_schemas

        try:
            response = client.post("/chat/completions", json=payload)
        except httpx.TimeoutException:
            return QueryResult(
                "",
                HTTPStatus.GATEWAY_TIMEOUT.value,
                "OpenRouter timed out.",
                MessageRole.SYSTEM,
            )
        except httpx.TransportError as e:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE.value, str(e), MessageRole.SYSTEM
            )

        try:
            body: Any = response.json()
        except ValueError:
            body = None

        # http errors
        if response.status_code >= 400:
            return QueryResult(
                "",
                response.status_code,
                self._openrouter_error_text(body, response.text),
                MessageRole.SYSTEM,
            )

        if not isinstance(body, dict):
            return QueryResult(
                "",
                HTTPStatus.BAD_GATEWAY.value,
                "Invalid (non-JSON) response from OpenRouter.",
                MessageRole.SYSTEM,
            )

        # OpenRouter can return an error object with a 200 status
        if body.get("error"):
            err = body["error"]
            code = err.get("code") if isinstance(err, dict) else None
            return QueryResult(
                "",
                code
                if isinstance(code, int) and code >= 400
                else HTTPStatus.BAD_GATEWAY.value,
                self._openrouter_error_text(body, ""),
                MessageRole.SYSTEM,
            )

        choices = body.get("choices") or []
        if not choices:
            return QueryResult(
                "",
                HTTPStatus.BAD_GATEWAY.value,
                "Empty response from OpenRouter.",
                MessageRole.SYSTEM,
            )

        choice = choices[0]
        if choice.get("error"):
            return QueryResult(
                "",
                HTTPStatus.BAD_GATEWAY.value,
                self._openrouter_error_text({"error": choice["error"]}, ""),
                MessageRole.SYSTEM,
            )

        message = choice.get("message") or {}

        tool_calls: list[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            args: Any = {}
            if isinstance(raw_args, str) and raw_args.strip():
                try:
                    args = json.loads(raw_args)
                except ValueError:
                    logger.warning(
                        "Invalid tool arguments JSON from model: %r", raw_args
                    )
            elif isinstance(raw_args, dict):
                args = raw_args
            if not isinstance(args, dict):
                args = {}
            tool_calls.append(
                ToolCall(fn.get("name", ""), dict(args), id=tc.get("id") or "")
            )

        usage = body.get("usage") or {}
        return QueryResult(
            message.get("content") or "",
            HTTPStatus.OK.value,
            "",
            MessageRole.HARNESS,
            tool_calls=tuple(tool_calls),
            thinking=message.get("reasoning") or None,
            prompt_tokens=usage.get("prompt_tokens") or 0,
            completion_tokens=usage.get("completion_tokens") or 0,
            finish_reason=choice.get("finish_reason") or "unknown",
        )

    # ==================
    # Cleanup Functions
    # ==================

    def destroy(self) -> None:
        """
        Close the connection. Safe to call more than once.
        """
        assert self._client is not None
        self._client.close()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.destroy()

    # =======================
    # Static Helper Functions
    # =======================

    @staticmethod
    def _wire_messages(messages: list[Message]) -> list[dict[str, object]]:
        """
        Converts a list of Message objects to a list of wire messages for sending to the LLM provider.

        Args:
            messages (list[Message]): The messages to convert.

        Returns:
            list[dict[str, object]]: The converted wire messages.
        """
        wire_messages: list[dict[str, object]] = []
        for msg in messages:
            wire: dict[str, object] = {
                "role": WIRE_ROLE[msg.role],
                "content": msg.content,
            }
            if msg.tool_calls:
                wire["tool_calls"] = [
                    {"function": {"name": c.name, "arguments": c.arguments}}
                    for c in msg.tool_calls
                ]
            if msg.tool_name:
                wire["tool_name"] = msg.tool_name
            wire_messages.append(wire)
        return wire_messages

    @staticmethod
    def _short_hash(o: object) -> str:
        import hashlib

        return hashlib.md5(
            json.dumps(o, sort_keys=True, default=str).encode()
        ).hexdigest()[:8]

    @staticmethod
    def _openrouter_error_text(body: Any, fallback: str) -> str:
        """Extracts a readable error message from an OpenRouter error body."""
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if isinstance(err, str):
                return err
        return fallback or "Unknown OpenRouter error."

    @staticmethod
    def _wire_messages_openrouter(messages: list[Message]) -> list[dict[str, object]]:
        """
        Converts Message objects to OpenAI/OpenRouter chat-completions messages.

        Differences from the Ollama wire format:
          - assistant tool_calls need an id, type="function", and arguments as a JSON string
          - tool results are role="tool" with a tool_call_id (not tool_name)
        """
        wire_messages: list[dict[str, object]] = []
        pending: list[tuple[str, str]] = []  # (tool name, call id) awaiting a result

        for i, msg in enumerate(messages):
            role = WIRE_ROLE[msg.role]

            if msg.tool_calls:
                pending = []
                calls: list[dict[str, object]] = []
                for j, c in enumerate(msg.tool_calls):
                    call_id = c.id or f"call_{i}_{j}"  # stable fallback id
                    pending.append((c.name, call_id))
                    calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                "arguments": json.dumps(c.arguments),
                            },
                        }
                    )
                wire_messages.append(
                    {"role": role, "content": msg.content or None, "tool_calls": calls}
                )
            elif role == "tool":
                call_id = ""
                for k, (name, cid) in enumerate(pending):
                    if name == msg.tool_name:
                        call_id = cid
                        del pending[k]
                        break
                wire_messages.append(
                    {"role": "tool", "tool_call_id": call_id, "content": msg.content}
                )
            else:
                wire_messages.append({"role": role, "content": msg.content})

        return wire_messages


class SandBox:
    """
    A class to manage connections to a sandbox environment and send queries.

    API:
        query(url: str, message: Message) -> QueryResult: Sends a query to the sandbox server and returns the result.
        destroy() -> None: Closes the connection and stops the sandbox container if this instance started it.
    """

    def __init__(self):
        # Build and run the Docker container for the sandbox server if it's not already running or if a new instance is requested
        self._connection = self._establish_sandbox()

    def destroy(self) -> None:
        """
        Close the connection, then stop the container if this instance started it.
        """
        self._connection.close()

    def query(self, message: Message) -> QueryResult:
        """
        Sends a query to the sandbox server.

        Args:
            message (Message): The message to send.

        Returns:
            QueryResult: The result of the query.

        Raises:
            QueryError: If the sandbox server is unavailable or if there is an error in the request
            TimeoutError: If the request to the sandbox server times out
            HTTPClient.HTTPException: If there is an HTTP error in the request to the sandbox server
        """
        if not hasattr(self, "_connection"):
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE, "No connection established."
            )

        try:
            arguments = json.loads(message.content)
        except ValueError as e:
            return QueryResult(
                "",
                HTTPStatus.BAD_REQUEST.value,
                f"tool arguments are not valid JSON: {e}",
                MessageRole.SYSTEM,
            )
        payload: dict[str, object] = {"name": message.tool_name, "arguments": arguments}

        try:
            self._connection.request(
                "POST",
                "/execute",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            response = self._connection.getresponse()
            text = response.read().decode("utf-8", errors="replace")
            if response.status >= 400:
                # keep the sandbox's own message, it is written for the model
                return QueryResult(
                    "", response.status, text or response.reason, MessageRole.SYSTEM
                )
            return QueryResult(
                text, response.status, response.reason, MessageRole.SYSTEM
            )
        except TimeoutError as e:
            self._connection.close()
            return QueryResult(
                "", HTTPStatus.GATEWAY_TIMEOUT.value, str(e), MessageRole.SYSTEM
            )
        except OSError as e:  # refused, reset, broken pipe
            self._connection.close()
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE.value, str(e), MessageRole.SYSTEM
            )
        except HTTPClient.HTTPException as e:
            self._connection.close()
            return QueryResult(
                "", HTTPStatus.INTERNAL_SERVER_ERROR.value, str(e), MessageRole.SYSTEM
            )

    # ==========================
    # Static Helper functions
    # ==========================

    @staticmethod
    def _establish_sandbox() -> HTTPClient.HTTPConnection:
        """
        Establishes a connection to the sandbox server running on localhost at port 7868.

        Returns:
            HTTPClient.HTTPConnection: An HTTP connection object to the sandbox server.
        """

        host, port = SANDBOX_LOCAL_URL.replace("http://", "", 1).split(":", 1)
        h = HTTPClient.HTTPConnection(host, int(port), timeout=120)
        if not h:
            raise ConnectionError(
                f"Failed to establish connection to sandbox server at {SANDBOX_LOCAL_URL}"
            )
        return h
