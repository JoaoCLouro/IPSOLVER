import enum
import os
import subprocess
from collections.abc import Callable
from http import HTTPStatus
from http import client as HTTPClient
from pathlib import Path
from typing import Any

"""
    A module for managing connections to different types of services.
    Provides classes and methods to establish connections, send requests, and handle responses
    for both local and cloud-based services as well as a sandbox environment.
    The module includes error handling and result unwrapping for query responses.
"""

ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()
)

LOCAL_ALIASES = ["ollama_local", "local"]
CLOUD_ALIASES = ["ollama_cloud", "cloud"]


class ConnectionType(enum.Enum):
    LLM = "LLM"
    SANDBOX = "SANDBOX"
    ERROR = "ERROR"


class ProviderType(enum.Enum):
    OLLAMA = "OLLAMA"
    OPENROUTER = "OPENROUTER"


class MessageRole(enum.Enum):
    HARNESS = 7869
    SANDBOX = 7868
    SYSTEM = "system"
    USER = "user"


class Message:
    """
    A class representing a message to be sent in a query.

    Attributes:
        content (str): The content of the message.
        role (MessageRole): The role of the message sender.
    """

    def __init__(self, role: MessageRole, content: str):
        self.role: MessageRole = role
        self.content: str = content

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
        error (QueryError): The error that occurred during the query, if any.
        role (MessageRole): The role of the message sender.

    API:
        unwrap() -> Message | QueryError: Unwraps the QueryResult, returning the result if no error occurred, or raising the error if it did.
        or_else(fn: Callable[[QueryError], QueryResult]) -> QueryResult: Returns the current QueryResult if no error occurred, or applies a function to the error and returns the result.
        is_ok() -> bool: Checks if the query result is OK (i.e., no error occurred).
        is_error() -> bool: Checks if the query result contains an error.
        map(func: Callable[[Any], Any]) -> QueryResult: Applies a function to the result of the query if no error occurred.
        map_err(func: Callable[[QueryError], QueryError]) -> QueryResult: Applies a function to the error of the query if an error occurred.
        inspect_err(fn: Callable[[QueryError], Any]) -> Any: Applies a function to the error for inspection purposes.
    """

    def __init__(
        self,
        result: str,
        error: int,
        reason: str,
        role: MessageRole = MessageRole.SYSTEM,
    ):
        self.err = QueryError(error, reason) if error != HTTPStatus.OK.value else None
        self.result = Message(role, result) if self.err is None else None

    def unwrap(self) -> Message:
        """
        Unwraps the QueryResult, returning the result if no error occurred, or raising the error if it did.

        Raises
            QueryError: If an error occurred during the query.

        Returns:
            Message | QueryError: The result of the query if no error occurred.
        """
        if self.err is not None:
            raise self.err
        assert self.result is not None
        return self.result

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

    def or_else(self, fn: Callable[[QueryError], QueryResult]) -> QueryResult:
        """
        Returns the current QueryResult if no error occurred, or applies a function to the error and returns the result.

        Args:
            fn (callable): A function that takes a QueryError and returns a QueryResult.

        Returns:
            QueryResult: The current QueryResult if no error occurred, or the result of applying the function to the error.
        """
        if self.err is None:
            return self
        return fn(self.err)

    def is_ok(self) -> bool:
        """
        Checks if the query result is OK (i.e., no error occurred).

        Returns:
            bool: True if the query was successful, False otherwise.
        """
        return self.err is None

    def is_error(self) -> bool:
        """
        Checks if the query result contains an error.

        Returns:
            bool: True if an error occurred during the query, False otherwise.
        """
        return self.err is not None

    def map(self, func: Callable[[Any], Any]) -> QueryResult:
        """
        Applies a function to the result of the query if no error occurred.

        Args:
            func (callable): A function to apply to the result.

        Returns:
            QueryResult: A new QueryResult with the function applied to the result, or the original error.
        """
        if self.err is not None:
            return self
        return QueryResult(func(self.result), HTTPStatus.OK.value, "")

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

        return QueryResult("", new_error.error_code, new_error.reason)

    def inspect_err(self, fn: Callable[[QueryError], Any]) -> Any:
        """
        Applies a function to the error for inspection purposes.

        Args:
            fn (callable): A function to apply to the error.

        Returns:
            Any: The result of applying the function to the error, or `None` if no error occurred.
        """
        if self.err is not None:
            return fn(self.err)
        return None


class Provider:
    """
    A class to manage connections to different types of services (local or cloud) and send queries.

    Attributes:
        type (ConnectionType): The type of connection (LLM, SANDBOX, or ERROR).
        provider (ProviderType): Type of provider in use (OLLAMA, OPENROUTER).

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
            # Build and run the Docker container for the local Ollama server if it's not already running
            if (
                not dry_run
                and not subprocess.run(
                    ["docker", "ps", "-q", "-f", "name=ollama"],
                    check=True,
                    capture_output=True,
                ).stdout
            ):
                subprocess.run(
                    ["docker", "build", "-t", "ollama", ROOT],
                    check=True,
                    cwd=ROOT,
                )
                subprocess.run(
                    [
                        "docker",
                        "run",
                        "-d",
                        "-p",
                        "7869:7869",
                        "--name",
                        "ollama",
                        "ollama",
                    ],
                    check=True,
                )

            self._connection = self._establish_ollama()
            self.type = ConnectionType.LLM
            self.provider = ProviderType.OLLAMA
            self.model = model
        # Handle cloud connection later
        else:
            self._connection = None
            self.type = ConnectionType.ERROR

    def query(self, url: str, message: Message) -> QueryResult:
        """
        Sends a query to the LLM provider.

        Args:
            url (str): The URL to send the query to.
            message (Message): The message to send.

        Returns:
            QueryResult: The result of the query.
        """
        if self._connection is None:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE, "No connection established."
            )

        if self.type == ConnectionType.LLM:
            return self._send_request(self._connection, url, message.content)
        # Handle cloud connection

        else:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE, "No connection established."
            )

    def destroy(self) -> None:
        """
        Close the connection. Safe to call more than once.
        """
        connection = getattr(self, "_connection", None)
        if connection is not None:
            connection.close()

            # Stops the Docker container if this instance started it
            subprocess.run(
                ["docker", "stop", "ollama"],
                check=False,
                capture_output=True,
                timeout=30,
            )
            self._connection = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore
        self.destroy()

    # ==========================
    # Static Helper functions
    # ==========================

    @staticmethod
    def _establish_ollama() -> HTTPClient.HTTPConnection:
        """
        Establishes a connection to the Ollama server running on localhost at port 7869.
        Returns:
            HTTPClient.HTTPConnection: An HTTP connection object to the Ollama server.
        """
        h = HTTPClient.HTTPConnection("localhost", 7869)
        return h

    @staticmethod
    def _establish_sandbox() -> HTTPClient.HTTPConnection:
        """
        Establishes a connection to the sandbox server running on localhost at port 7868.

        Returns:
            HTTPClient.HTTPConnection: An HTTP connection object to the sandbox server.
        """
        h = HTTPClient.HTTPConnection("localhost", 7868)
        return h

    @staticmethod
    def _send_request(
        connection: HTTPClient.HTTPConnection, url: str, request: str
    ) -> QueryResult:
        """
        Sends a POST request to the specified URL using the provided HTTP connection and request body.

        Args:
            connection (HTTPClient.HTTPConnection): Connection object to send the request through.
            url (str): The URL to send the request to.
            request (str): The request body.

        Returns:
            QueryResult: A QueryResult object containing the response content, HTTP status, and reason phrase.
        """
        connection.request("POST", url, body=request)
        response = connection.getresponse()

        match connection:
            case HTTPClient.HTTPConnection(
                host="localhost", port=MessageRole.HARNESS.value
            ):
                role = MessageRole.HARNESS
            case HTTPClient.HTTPConnection(
                host="localhost", port=MessageRole.SANDBOX.value
            ):
                role = MessageRole.SANDBOX
            case _:
                role = MessageRole.SYSTEM  # Default role if connection type is unknown

        # contents order is [response body, HTTP status code, reason phrase]
        return QueryResult(
            response.read().decode(), HTTPStatus(response.status), response.reason, role
        )


class SandBox(Provider):
    """
    A class to manage connections to a sandbox environment and send queries.

    API:
        query(url: str, message: Message) -> QueryResult: Sends a query to the sandbox server and returns the result.
        destroy() -> None: Closes the connection and stops the sandbox container if this instance started it.
    """

    def __init__(self, new: bool = False, dry_run: bool = False):
        # Build and run the Docker container for the sandbox server if it's not already running or if a new instance is requested
        self._owns_container = False
        self._connection = None

        if not dry_run and (
            new
            or not subprocess.run(
                ["docker", "ps", "-q", "-f", "name=sandbox"],
                check=True,
                capture_output=True,
            ).stdout
        ):
            if new:
                # Clear any stale container holding the name
                subprocess.run(
                    ["docker", "rm", "-f", "sandbox"], check=False, capture_output=True
                )

            subprocess.run(
                ["docker", "build", "-t", "sandbox", ROOT], check=True, cwd=ROOT
            )
            subprocess.run(
                [
                    "docker",
                    "run",
                    "-d",
                    "--rm",
                    "-p",
                    "7868:7868",
                    "--name",
                    "sandbox",
                    "sandbox",
                ],
                check=True,
            )
            self._owns_container = True

        if not dry_run:
            self._connection = Provider._establish_sandbox()

    def destroy(self) -> None:
        """
        Close the connection, then stop the container if this instance started it.
        """
        if self._connection:
            self._connection.close()
            # If this instance owns the container, stop it
            if getattr(self, "_owns_container", False):
                subprocess.run(
                    ["docker", "stop", "sandbox"],
                    check=False,
                    capture_output=True,
                    timeout=30,
                )
                self._owns_container = False
            self._connection = None

    def query(self, url: str, message: Message) -> QueryResult:
        """
        Sends a query to the sandbox server.

        Args:
            url (str): The URL to send the query to.
            message (Message): The message to send.

        Returns:
            QueryResult: The result of the query.
        """
        assert self._connection is not None, "Connection has not been established."
        return Provider._send_request(self._connection, url, message.content)
