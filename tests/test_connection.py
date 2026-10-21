from unittest.mock import MagicMock, Mock

from ipsolver.l1_connection_shell.provider import Provider, QueryError


def test_establish_ollama():
    connection = Provider._establish_ollama()  # type: ignore
    assert connection.host == "localhost"
    assert connection.port == 7869
    connection.close()


def test_establish_sandbox():
    connection = Provider._establish_sandbox()  # type: ignore
    assert connection.host == "localhost"
    assert connection.port == 7868
    connection.close()


def test_send_request():
    connection = MagicMock()
    mock_response = Mock()
    connection.getresponse.return_value = mock_response
    url = "/test"
    request_body = '{"key": "value"}'

    # Mock the response for testing
    mock_response.read.return_value = b'{"response": "success"}'
    mock_response.status = 200
    mock_response.reason = "OK"

    result, status, reason = Provider._send_request(connection, url, request_body)  # type: ignore

    assert status == 200
    assert reason == "OK"
    assert result == '{"response": "success"}'

    connection.request.assert_called_once()
    connection.close()


def test_provider_query_succeeds():
    # Mock the _send_request method to return a predefined response
    Provider._send_request = MagicMock(
        return_value=('{"response": "success"}', 200, "OK")
    )  # type: ignore

    provider = Provider("local")  # Assuming "local" is a valid type for LLM
    url = "/test"
    request_body = '{"key": "value"}'

    try:
        result = provider.query(url, request_body).unwrap()
    except QueryError as e:
        assert False, f"Query raised an exception: {e}"

    assert result == '{"response": "success"}'

    Provider._send_request.assert_called_once_with(
        provider.connection, url, request_body
    )  # type: ignore


def test_provider_query_error():
    # Mock the _send_request method to return an error response
    Provider._send_request = MagicMock(return_value=("", 500, "Internal Server Error"))  # type: ignore

    provider = Provider("local")  # Assuming "local" is a valid type for LLM
    url = "/test"
    request_body = '{"key": "value"}'

    try:
        provider.query(url, request_body).unwrap()
        assert False, "Expected QueryError was not raised."
    except QueryError as e:
        assert isinstance(e, QueryError), f"Expected QueryError, got {type(e)}"
        assert str(e) == "QueryError 500: Internal Server Error"

    Provider._send_request.assert_called_once_with(
        provider.connection, url, request_body
    )  # type: ignore


def main():
    test_establish_ollama()
    test_establish_sandbox()
    test_send_request()
    test_provider_query_succeeds()
    test_provider_query_error()


if __name__ == "__main__":
    main()
