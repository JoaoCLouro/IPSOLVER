import enum
import json
import os
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from http import HTTPStatus
from http import client as HTTPClient

import httpx
from ollama import AsyncClient, ChatResponse, Client, ResponseError

from ipsolver.defaults import OLLAMA_LOCAL_URL, SANDBOX_LOCAL_URL

"""
    A module for managing connections to different types of services.
    Provides classes and methods to establish connections, send requests, and handle responses
    for both local and cloud-based services as well as a sandbox environment.
    The module includes error handling and result unwrapping for query responses.
"""


LOCAL_ALIASES = ["ollama_local", "local"]
CLOUD_ALIASES = ["ollama_cloud", "cloud"]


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
    ):
        self.role: MessageRole = role
        self.content: str = content
        self.tool_calls: tuple[ToolCall, ...] = (
            tool_calls  # on the model's tool requests
        )
        self.tool_name: str | None = (
            tool_name  # on SANDBOX messages carrying a tool result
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
            Message(role, result, tool_calls=tool_calls) if self.err is None else None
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

    def map_err(self, func: Callable[[QueryError], QueryError]) -> QueryResult:
        """
        Applies a function to the error of the query if an error occurred.

        Args:
            func (callable): A function to apply to the error.

        Returns:
            QueryResult: A new QueryResult with the function applied to the error, or the original result.
        """
        if self.err is None:
            return self
        new_error = func(self.err)
        assert new_error is not None
        return QueryResult("", new_error.error_code, new_error.reason)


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
        type: str,
        provider: ProviderType = ProviderType.OLLAMA,
        model: str = os.getenv("OLLAMA_MODEL", "qwen3:4b"),
        dry_run: bool = False,
    ):
        """
        Initializes the Provider with the specified connection type.

        Args:
            type (str): The type of connection to establish.
            provider (ProviderType): Type of provider in use (OLLAMA, OPENROUTER).
            model (str): The model to use for the connection.
            dry_run (bool): If True, does not establish a connection (used for testing).
        """

        if type in LOCAL_ALIASES:
            self.provider = ProviderType.OLLAMA
            self.model = model
            self._client = Client(
                host=OLLAMA_LOCAL_URL,
                timeout=httpx.Timeout(300.0, connect=60.0, read=300.0, write=60.0),
            )

        else:
            self.provider = ProviderType.OPENROUTER
            self.model = model
            self._client = None
            self._async_client = None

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

        wire_messages = self._wire_messages(messages)

        # Use the Ollama client to send the message
        try:
            chat_response: ChatResponse = self._client.chat(  # type: ignore
                model=self.model,
                messages=wire_messages,
                tools=tool_schemas or None,
                stream=False,
                keep_alive=True,
            )
        except ResponseError as e:
            print(f"\n[DEBUG] Ollama 500 Error: {e.error}\n")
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

        reply = chat_response.message
        return QueryResult(
            reply.content or "",
            HTTPStatus.OK.value,
            "",
            MessageRole.HARNESS,
            tool_calls=tuple(
                ToolCall(c.function.name, dict(c.function.arguments))
                for c in (reply.tool_calls or ())
            ),
            thinking=reply.thinking,
            prompt_tokens=chat_response.prompt_eval_count or 0,
            completion_tokens=chat_response.eval_count or 0,
            finish_reason=chat_response.done_reason or "unknown",
        )

    async def async_query(
        self,
        messages: list[Message],
        tool_schemas: list[dict[str, object]],
        sandbox: SandBox,
    ) -> QueryResult:
        """
        Asynchronously sends a query to the LLM provider.

        Args:
            messages (list[Message]): The messages to send.
            tool_schemas (list[dict]): The schemas of the tools available.
            sandbox (SandBox): The sandbox environment for executing tool calls.

        Returns:
            QueryResult: The result of the query.
        """
        client = AsyncClient(
            host=OLLAMA_LOCAL_URL,
            timeout=httpx.Timeout(300.0, connect=60.0, read=300.0, write=60.0),
        )

        stream = await client.chat(  # type: ignore
            model=self.model,
            messages=self._wire_messages(messages),
            tools=tool_schemas or None,
            stream=True,
            keep_alive=True,
        )

        messages = await self._handle_stream(
            stream=stream,
            messages=messages,
            tool_schemas=tool_schemas,
            sandbox=sandbox,
        )

        content = messages[-1].content if messages else ""

        return QueryResult(
            content,
            HTTPStatus.OK.value,
            "",
            MessageRole.HARNESS,
        )

    async def _handle_stream(
        self,
        stream: AsyncIterator[ChatResponse],
        messages: list[Message],
        tool_schemas: list[dict[str, object]],
        sandbox: SandBox,
    ) -> list[Message]:
        """
        Asynchronously handles a stream of ChatResponse objects,
        processing each message and executing any tool calls as needed.

        Args:
            stream (AsyncIterator[ChatResponse]): An asynchronous iterator of ChatResponse objects.
            messages (list[Message]): The current list of messages in the conversation.
            tool_schemas (list[dict[str, object]]): The schemas of the tools available
            sandbox (SandBox): The sandbox environment for executing tool calls.

        Returns:
            list[Message]: The updated list of messages after processing the stream.
        """
        async for chunk in stream:
            message = chunk.message
            print("Analyzing input", end="\n", flush=True)

            if message.tool_calls:
                print("Executing tools", end="\n", flush=True)
                for tool_call_data in message.tool_calls:
                    # Convert the tool call data to a ToolCall object
                    tool_call = ToolCall(
                        tool_call_data.function.name,
                        dict(tool_call_data.function.arguments),
                    )
                    tool_req = Message(
                        role=MessageRole.HARNESS,
                        tool_name=tool_call.name,
                        content=str(tool_call.arguments),
                    )
                    # Execute the tool in the sandbox and get the result
                    result = sandbox.query(tool_req).unwrap_or_else(
                        lambda _, name=tool_call.name: Message(
                            role=MessageRole.SYSTEM,
                            content=f"Error: Unable to execute tool '{name}' in sandbox.",
                        )
                    )
                    # Append the result of the tool execution to the messages
                    messages.append(
                        Message(
                            role=MessageRole.HARNESS,
                            content=result.content,
                            tool_calls=(tool_call,),
                        )
                    )

                    # Refead the updated messages back to the client for further processing
                    new_stream = await self.client.chat(  # type: ignore
                        model=self.model,
                        messages=self._wire_messages(messages),
                        tools=tool_schemas or None,
                        stream=True,
                        keep_alive=True,
                    )

                    return await self._handle_stream(
                        new_stream,  # type: ignore
                        messages,
                        tool_schemas,
                        sandbox,
                    )
        return messages

    def destroy(self) -> None:
        """
        Close the connection. Safe to call more than once.
        """
        assert self._client is not None
        self._client.close()

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore
        self.destroy()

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
        """
        if not hasattr(self, "_connection"):
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE, "No connection established."
            )

        # Prepare the request payload
        # The payload has the expected fields of the sandbox server:
        # name and arguments for the tool call, along with all tools available in the sandbox.
        # The sandbox server will execute the tool call and return the result.
        payload: dict[str, object] = {
            "name": message.tool_name,
            "arguments": message.content,
        }

        # Send the request to the sandbox server
        try:
            self._connection.request(
                "POST",
                "/execute",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            response = self._connection.getresponse()
            response_data = json.loads(response.read())
            return QueryResult(
                response_data.get("result", ""),
                response.status,
                response_data.get("reason", ""),
                MessageRole.HARNESS,
                tool_calls=tuple(
                    ToolCall(c["function"]["name"], c["function"]["arguments"])
                    for c in response_data.get("tool_calls", [])
                ),
                thinking=response_data.get("thinking"),
                prompt_tokens=response_data.get("prompt_tokens", 0),
                completion_tokens=response_data.get("completion_tokens", 0),
                finish_reason=response_data.get("finish_reason", ""),
            )
        except HTTPClient.HTTPException as e:
            return QueryResult(
                "", HTTPStatus.INTERNAL_SERVER_ERROR, str(e), MessageRole.SYSTEM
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
        h = HTTPClient.HTTPConnection(host, int(port))
        return h
