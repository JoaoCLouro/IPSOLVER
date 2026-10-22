import enum
from collections.abc import Callable
from http import HTTPStatus
from http import client as HTTPClient
from typing import Any

"""
    A module for managing connections to different types of services.
    Provides classes and methods to establish connections, send requests, and handle responses
    for both local and cloud-based services as well as a sandbox environment.
    The module includes error handling and result unwrapping for query responses.

    Usable classes:

    - Provider:
        - Establishes connections to local or cloud services and sends queries.
        - API:
            - __init__(type: str): Initializes the provider with a specified connection type.
            - query(url: str, request: str) -> QueryResult: Sends a query to the service and returns the result.
    - SandBox:
        - Establishes a connection to a sandbox environment and sends queries.
        - API:
            - __init__(): Initializes the sandbox provider.
            - query(url: str, request: str) -> QueryResult: Sends a query to the sandbox and returns the result.
    - QueryResult:
        - Encapsulates the result of a query, including any errors that may have occurred.
        - API:
            - __init__(result: Any, error: QueryError): Initializes the query result with a result and an optional error.
            - unwrap() -> Any | QueryError: Returns the result if no error occurred, or raises the error if it did.
            - or_else(fn: Callable[[QueryError], QueryResult]) -> QueryResult: Returns the current result if no error occurred, or applies a function to the error and returns the result.
            - is_ok() -> bool: Checks if the query result is OK (i.e., no error occurred).
            - is_error() -> bool: Checks if the query result contains an error.
            - map(func: Callable[[Any], Any]) -> QueryResult: Applies a function to the result if no error occurred.
            - map_err(func: Callable[[QueryError], QueryError]) -> QueryResult: Applies a function to the error if an error occurred.
            - inspect_err(fn: Callable[[QueryError], Any]) -> Any: Applies a function to the error for inspection purposes.
    - QueryError:
        - Custom exception class for handling query errors.
        - API:
            - __init__(error_code: int, reason: str): Initializes the error with a specific error code and reason.
            - is_client_error() -> bool: Checks if the error is a client-side error (HTTP status code 4xx).
            - is_server_error() -> bool: Checks if the error is a server-side error (HTTP status code 5xx).

"""


LOCAL_ALIASES = ["ollama_local", "local"]
CLOUD_ALIASES = ["ollama_cloud", "cloud"]


class ConnectionType(enum.Enum):
    LLM = "LLM"
    SANDBOX = "SANDBOX"
    ERROR = "ERROR"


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
        result (Any): The result of the query.
        error (QueryError): The error that occurred during the query, if any.

    API:
        - __init__(result: Any, error: int, reason: str): Initializes the QueryResult with a result and an optional error.
        - unwrap() -> Any | QueryError: Unwraps the QueryResult, returning the result if no error occurred, or raising the error if it did.
        - or_else(fn: Callable[[QueryError], QueryResult]) -> QueryResult: Returns the current QueryResult if no error occurred, or applies a function to the error and returns the result.
        - is_ok() -> bool: Checks if the query result is OK (i.e., no error occurred).
        - is_error() -> bool: Checks if the query result contains an error.
        - map(func: Callable[[Any], Any]) -> QueryResult: Applies a function to the result of the query if no error occurred.
        - map_err(func: Callable[[QueryError], QueryError]) -> QueryResult: Applies a function to the error of the query if an error occurred.
        - inspect_err(fn: Callable[[QueryError], Any]) -> Any: Applies a function to the error for inspection purposes.
    """

    def __init__(self, result: Any, error: int, reason: str):
        self.result = result
        self.error = QueryError(error, reason) if error != HTTPStatus.OK.value else None

    def unwrap(self) -> Any | QueryError:
        """
        Unwraps the QueryResult, returning the result if no error occurred, or raising the error if it did.

        Raises
            QueryError: If an error occurred during the query.

        Returns:
            Any: The result of the query if no error occurred.
        """
        if self.error is not None:
            raise self.error
        return self.result

    def or_else(self, fn: Callable[[QueryError], QueryResult]) -> QueryResult:
        """
        Returns the current QueryResult if no error occurred, or applies a function to the error and returns the result.

        Args:
            fn (callable): A function that takes a QueryError and returns a QueryResult.

        Returns:
            QueryResult: The current QueryResult if no error occurred, or the result of applying the function to the error.
        """
        if self.error is None:
            return self
        return fn(self.error)

    def is_ok(self) -> bool:
        """
        Checks if the query result is OK (i.e., no error occurred).

        Returns:
            bool: True if the query was successful, False otherwise.
        """
        return self.error is None

    def is_error(self) -> bool:
        """
        Checks if the query result contains an error.

        Returns:
            bool: True if an error occurred during the query, False otherwise.
        """
        return self.error is not None

    def map(self, func: Callable[[Any], Any]) -> QueryResult:
        """
        Applies a function to the result of the query if no error occurred.

        Args:
            func (callable): A function to apply to the result.

        Returns:
            QueryResult: A new QueryResult with the function applied to the result, or the original error.
        """
        if self.error is not None:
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
        if self.error is None:
            return self
        new_error = func(self.error)
        return QueryResult(self.result, new_error.error_code, new_error.reason)

    def inspect_err(self, fn: Callable[[QueryError], Any]) -> Any:
        """
        Applies a function to the error for inspection purposes.

        Args:
            fn (callable): A function to apply to the error.

        Returns:
            Any: The result of applying the function to the error, or an empty string if no error occurred.
        """
        if self.error is not None:
            return fn(self.error)
        return


class Provider:
    """
    A class to manage connections to different types of services (local or cloud) and send queries.

    API:
        - __init__(type: str): Initializes the provider with a specified connection type.
        - query(url: str, request: str) -> QueryResult: Sends a query to the service and returns the result.
    """

    def __init__(self, type: str):
        if type in LOCAL_ALIASES:
            self.connection = self._establish_ollama()
            self.type = ConnectionType.LLM
        elif type in CLOUD_ALIASES:
            self.connection = self._establish_sandbox()
            self.type = ConnectionType.LLM
        else:
            self.connection = None
            self.type = ConnectionType.ERROR

    def query(self, url: str, request: str) -> QueryResult:
        """
        Sends a query to the LLM provider.

        Args:
            url (str): The URL to send the query to.
            request (str): The query body.

        Returns:
            QueryResult: The result of the query.
        """
        if self.connection is None:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE, "No connection established."
            )

        if self.type == ConnectionType.LLM:
            answer, error, reason = self._send_request(self.connection, url, request)
            return QueryResult(answer, error, reason)
        # Handle cloud connection

        else:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE, "No connection established."
            )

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
    ) -> tuple[str, HTTPStatus, str]:
        """
        Sends a POST request to the specified URL using the provided HTTP connection and request body.

        Args:
            connection (HTTPClient.HTTPConnection): Connection object to send the request through.
            url (str): The URL to send the request to.
            request (str): The request body.

        Returns:
            tuple[str, HTTPStatus, str]: The response from the server, the status code, and its message.
        """
        connection.request("POST", url, body=request)
        response = connection.getresponse()
        return (response.read().decode(), HTTPStatus(response.status), response.reason)


class SandBox(Provider):
    """
    A class to manage connections to a sandbox environment and send queries.

    API:
        - __init__(): Initializes the sandbox provider.
        - query(url: str, request: str) -> QueryResult: Sends a query to the sandbox and returns the result.
    """

    def __init__(self):
        self.connection = Provider._establish_sandbox()
        self.type = ConnectionType.SANDBOX

    def query(self, url: str, request: str) -> QueryResult:
        """
        Sends a query to the sandbox server.

        Args:
            url (str): The URL to send the query to.
            request (str): The query body.

        Returns:
            QueryResult: The result of the query.
        """
        assert self.connection is not None, "Connection has not been established."
        answer, error, reason = Provider._send_request(self.connection, url, request)
        return QueryResult(answer, error, reason)
