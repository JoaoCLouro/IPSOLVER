import enum
from http import HTTPStatus
from http import client as HTTPClient
from typing import Any

"""
    A module for managing connections to different types of services.
    Provides classes and methods to establish connections, send requests, and handle responses
    for both local and cloud-based services as well as a sandbox environment.
    The module includes error handling and result unwrapping for query responses.
"""


LOCAL_ALIASES = ["ollama_local", "local"]
CLOUD_ALIASES = ["ollama_cloud", "cloud"]


class ConnectionType(enum.Enum):
    LLM = "LLM"
    SANDBOX = "SANDBOX"
    ERROR = "ERROR"


class QueryError(Exception):
    def __init__(self, error_code: int, reason: str):
        self.error_code = error_code
        self.reason = reason
        # super() enables raising the exception with the custom message
        super().__init__(f"QueryError {error_code}: {reason}")


class QueryResult:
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


class Provider:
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
