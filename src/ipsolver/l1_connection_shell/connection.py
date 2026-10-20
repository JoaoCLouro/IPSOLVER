from http import HTTPStatus
from http import client as HTTPClient

"""
Establishes connections to the Ollama and sandbox servers.
Provides functions to send requests through these connections.
"""


def establish_ollama() -> HTTPClient.HTTPConnection:
    """
    Establishes a connection to the Ollama server running on localhost at port 7869.
    Returns:
        HTTPClient.HTTPConnection: An HTTP connection object to the Ollama server.
    """
    h = HTTPClient.HTTPConnection("localhost", 7869)
    return h


def establish_sandbox() -> HTTPClient.HTTPConnection:
    """
    Establishes a connection to the sandbox server running on localhost at port 7868.

    Returns:
        HTTPClient.HTTPConnection: An HTTP connection object to the sandbox server.
    """
    h = HTTPClient.HTTPConnection("localhost", 7868)
    return h


def send_request(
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
    connection.request(
        "POST", url, body=request, headers={"Content-Type": "application/json"}
    )
    response = connection.getresponse()
    return (response.read().decode(), HTTPStatus(response.status), response.reason)
