from unittest.mock import MagicMock, Mock

import ipsolver.l1_connection_shell.connection as Connection


def test_establish_ollama():
    connection = Connection.establish_ollama()
    assert connection.host == "localhost"
    assert connection.port == 7869
    connection.close()


def test_establish_sandbox():
    connection = Connection.establish_sandbox()
    assert connection.host == "localhost"
    assert connection.port == 7868
    connection.close()


def test_send_request():
    connection = MagicMock()
    mock_response = Mock()
    connection.getresponse.return_value = mock_response
    url = "http://google.com"
    request_body = '{"key": "value"}'

    # Mock the response for testing
    mock_response.read.return_value = b'{"response": "success"}'
    mock_response.status = 200
    mock_response.reason = "OK"

    result, status, reason = Connection.send_request(connection, url, request_body)

    assert status == 200
    assert reason == "OK"
    assert result == '{"response": "success"}'

    connection.request.assert_called_once()
    connection.close()


def main():
    test_establish_ollama()
    test_establish_sandbox()
    test_send_request()


if __name__ == "__main__":
    main()
