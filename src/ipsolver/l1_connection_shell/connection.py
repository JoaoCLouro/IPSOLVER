from http import HTTPStatus
from http import client as HTTPClient

"""_summary_"""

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
) -> str:
    """
    Sends a POST request to the specified URL using the provided HTTP connection and request body.

    Args:
        connection (HTTPClient.HTTPConnection): Connection object to send the request through.
        url (str): The URL to send the request to.
        request (str): The request body.

    Returns:
        str: The response from the server.
    """
    connection.request("POST", url, body=request)
    response = connection.getresponse()
    if response.status != HTTPStatus.OK:
        # Handle not success
        _handle_failure(response.status)
    return response.read().decode()

def _handle_failure(status_code: int) -> None:
    """
    Handles failure based on the HTTP status code.
    TO COMPLETE: Implement specific handling for different status codes.
    """
    match status_code:
        case HTTPStatus.BAD_REQUEST:
            # TODO
            pass
        case HTTPStatus.UNAUTHORIZED:
            # TODO
            pass
        case HTTPStatus.FORBIDDEN:
            # TODO
            pass
        case HTTPStatus.NOT_FOUND:
            # TODO
            pass
        case HTTPStatus.INTERNAL_SERVER_ERROR:
            # TODO
            pass
        case HTTPStatus.BAD_GATEWAY:
            # TODO
            pass