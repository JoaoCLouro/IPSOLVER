import enum
from http import HTTPStatus
from typing import Any

from ..l1_connection_shell import connection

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
        return self.result if self.error is None else self.error


class Provider:
    def __init__(self, type: str):
        if type in LOCAL_ALIASES:
            self.connection = connection.establish_ollama()
            self.type = "LLM"
        elif type in CLOUD_ALIASES:
            self.type = "LLM"
        else:
            self.connection = None
            self.type = "ERROR"

    def query(self, url: str, request: str) -> QueryResult:

        if self.connection is None:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE, "No connection established."
            )

        if self.type == "LLM":
            answer, error, reason = connection.send_request(
                self.connection, url, request
            )
            return QueryResult(answer, error, reason)
        # Handle cloud connection

        else:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE, "No connection established."
            )
