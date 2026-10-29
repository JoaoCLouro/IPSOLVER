from unittest.mock import MagicMock, Mock, patch

import pytest

from ipsolver.l1_connection_shell.provider import (
    Message,
    MessageRole,
    Provider,
    QueryError,
    QueryResult,
    SandBox,
)


@pytest.mark.skip("Temporarily ignoring tests for connection and query functionality.")
def test_establish_ollama():
    connection = Provider._establish_ollama()  # type: ignore
    assert connection.host == "localhost"
    assert connection.port == 7869
    connection.close()


@pytest.mark.skip("Temporarily ignoring tests for connection and query functionality.")
def test_establish_sandbox():
    connection = Provider._establish_sandbox()  # type: ignore
    assert connection.host == "localhost"
    assert connection.port == 7868
    connection.close()


@pytest.mark.skip("Temporarily ignoring tests for connection and query functionality.")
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

    try:
        message: Message = Provider._send_request(  # type: ignore
            connection, url, request_body
        ).unwrap()  # type: ignore
    except QueryError as e:
        assert False, f"Query raised an exception: {e}"

    assert message.content == '{"response": "success"}'
    assert message.role == MessageRole.SYSTEM

    connection.request.assert_called_once()
    connection.close()


@pytest.mark.skip("Temporarily ignoring tests for connection and query functionality.")
def test_provider_query_succeeds():
    # patch.object restores the original method when the block exits,
    # so the mock doesn't leak into other tests.
    with patch.object(
        Provider,
        "_send_request",
        return_value=QueryResult('{"response": "success"}', 200, "OK"),
    ) as send:
        provider = Provider("local", dry_run=True)
        url = "/test"
        request_body = '{"key": "value"}'
        message = Message(content=request_body, role=MessageRole.USER)

        response = provider.query(url, message).unwrap()

        assert response.content == '{"response": "success"}'
        assert response.role == MessageRole.SYSTEM
        send.assert_called_once_with(provider._connection, url, request_body)  # type: ignore


@pytest.mark.skip("Temporarily ignoring tests for connection and query functionality.")
def test_provider_query_error():
    with patch.object(
        Provider,
        "_send_request",
        return_value=QueryResult("", 500, "Internal Server Error"),
    ) as send:
        provider = Provider("local", dry_run=True)
        url = "/test"
        request_body = '{"key": "value"}'
        message = Message(content=request_body, role=MessageRole.USER)

        with pytest.raises(QueryError) as exc:
            provider.query(url, message).unwrap()

        assert str(exc.value) == "QueryError 500: Internal Server Error"
        send.assert_called_once_with(provider._connection, url, request_body)  # type: ignore


@pytest.mark.skip("Temporarily ignoring tests for connection and query functionality.")
def test_sandbox_query_succeeds():
    # Patch object is better than a Mock because it releases the directory after the test is done, preventing resource leaks.
    with patch.object(
        Provider,
        "_send_request",
        return_value=QueryResult('{"response": "success"}', 200, "OK"),
    ) as send:
        sandbox = SandBox(new=True)
        url = "/test"
        request_body = '{"key": "value"}'
        message = Message(content=request_body, role=MessageRole.USER)

        response = sandbox.query(url, message).unwrap()

        assert response.content == '{"response": "success"}'
        assert response.role == MessageRole.SYSTEM
        send.assert_called_once_with(sandbox._connection, url, request_body)  # type: ignore
        sandbox.destroy()  # Clean up the sandbox after the test


@pytest.mark.skip("Temporarily ignoring tests for connection and query functionality.")
def test_sandbox_query_error():
    # Patch object is better than a Mock because it releases the directory after the test is done, preventing resource leaks.
    with patch.object(
        Provider,
        "_send_request",
        return_value=QueryResult("", 500, "Internal Server Error"),
    ) as send:
        sandbox = SandBox(new=True)
        url = "/test"
        request_body = '{"key": "value"}'
        message = Message(content=request_body, role=MessageRole.USER)

        with pytest.raises(QueryError) as exc:
            sandbox.query(url, message).unwrap()

        assert str(exc.value) == "QueryError 500: Internal Server Error"
        send.assert_called_once_with(sandbox._connection, url, request_body)  # type: ignore
        sandbox.destroy()  # Clean up the sandbox after the test


@pytest.mark.skip("Temporarily ignoring tests for connection and query functionality.")
def test_error_inspection():
    # Create a QueryResult with an error
    error_result = QueryResult("", 404, "Not Found")
    assert error_result.is_error() is True
    assert error_result.inspect_err(lambda e: str(e)) == "QueryError 404: Not Found"

    # Create a QueryResult without an error
    success_result = QueryResult("Success", 200, "OK")
    assert success_result.is_error() is False
    assert success_result.inspect_err(lambda e: str(e)) == None


@pytest.mark.skip("Temporarily ignoring tests for connection and query functionality.")
def test_query_result_unwrap():
    # Test unwrap on a successful QueryResult
    success_result = QueryResult("Success", 200, "OK")
    message = success_result.unwrap()
    assert isinstance(message, Message)
    assert message.content == "Success"
    assert message.role == MessageRole.SYSTEM

    # Test unwrap on an error QueryResult
    error_result = QueryResult("", 500, "Internal Server Error")
    try:
        error_result.unwrap()
        assert False, "Expected QueryError was not raised."
    except QueryError as e:
        assert str(e) == "QueryError 500: Internal Server Error"


@pytest.mark.skip("Temporarily ignoring tests for connection and query functionality.")
def test_query_result_map():
    # Test map on a successful QueryResult
    success_result = QueryResult("Success", 200, "OK")

    mapped_success_result = success_result.map(lambda x: x.content + " Modified")
    assert mapped_success_result.is_error() is False

    message = mapped_success_result.unwrap()
    assert isinstance(message, Message)
    assert message.content == "Success Modified"
    assert message.role == MessageRole.SYSTEM

    # Test map on an error QueryResult
    error_result = QueryResult("", 400, "Bad Request")
    mapped_error_result = error_result.map(lambda x: x.content + " Modified")
    assert mapped_error_result.is_error() is True
    assert (
        mapped_error_result.inspect_err(lambda e: str(e))
        == "QueryError 400: Bad Request"
    )


@pytest.mark.skip("Temporarily ignoring tests for connection and query functionality.")
def test_query_result_map_err():
    # Test map_err on an error QueryResult
    error_result = QueryResult("", 400, "Bad Request")
    mapped_error_result = error_result.map_err(
        lambda e: QueryError(e.error_code + 1, "Modified Error")
    )
    assert mapped_error_result.is_error() is True
    assert (
        mapped_error_result.inspect_err(lambda e: str(e))
        == "QueryError 401: Modified Error"
    )

    # Test map_err on a successful QueryResult
    success_result = QueryResult("Success", 200, "OK")
    mapped_success_result = success_result.map_err(
        lambda e: QueryError(e.error_code + 1, "Modified Error")
    )
    assert mapped_success_result.is_error() is False
    message = mapped_success_result.unwrap()
    assert isinstance(message, Message)
    assert message.content == "Success"
    assert message.role == MessageRole.SYSTEM


@pytest.mark.skip("Temporarily ignoring tests for connection and query functionality.")
def test_query_result_is_ok():
    # Test is_ok on a successful QueryResult
    success_result = QueryResult("Success", 200, "OK")
    assert success_result.is_ok() is True

    # Test is_ok on an error QueryResult
    error_result = QueryResult("", 400, "Bad Request")
    assert error_result.is_ok() is False


@pytest.mark.skip("Temporarily ignoring tests for connection and query functionality.")
def test_query_result_or_else():
    # Test or_else on a successful QueryResult
    success_result = QueryResult("Success", 200, "OK")
    or_else_result = success_result.or_else(lambda e: QueryResult("Default", 200, "OK"))
    message = or_else_result.unwrap()
    assert isinstance(message, Message)
    assert message.content == "Success"

    # Test or_else on an error QueryResult
    error_result = QueryResult("", 400, "Bad Request")
    or_else_result = error_result.or_else(lambda e: QueryResult("Default", 200, "OK"))
    message = or_else_result.unwrap()
    assert isinstance(message, Message)
    assert message.content == "Default"


def main():
    # test_establish_ollama()
    # test_establish_sandbox()
    # test_send_request()
    # test_sandbox_query_succeeds()
    # test_sandbox_query_error()
    # test_provider_query_succeeds()
    # test_provider_query_error()
    # test_error_inspection()
    # test_query_result_unwrap()
    # test_query_result_map()
    # test_query_result_map_err()
    # test_query_result_is_ok()
    # test_query_result_or_else()

    # Ignore tests for now
    pass


if __name__ == "__main__":
    main()
