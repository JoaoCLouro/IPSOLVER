import signal
from http import HTTPStatus
from unittest.mock import MagicMock, patch

import pytest

from ipsolver.l1_connection_shell.sandbox import (
    _Handler,  # type: ignore
    await_connections,
    dispatch,
)
from ipsolver.l2_tools.registry import ToolExecutionError


@pytest.fixture
def mock_tools():
    registry = MagicMock()
    registry.get_schemas.return_value = [
        {
            "function": {
                "name": "test_tool",
                "parameters": {"properties": {}, "required": []},
            }
        }
    ]
    return registry


@pytest.fixture
def mock_handler():
    """
    Bypasses BaseHTTPRequestHandler socket initialization to test routing logic.

    Returns:
        _Handler: An instance of the _Handler class with mocked attributes.
    """
    handler = _Handler.__new__(_Handler)
    handler.tools = MagicMock()
    handler.wfile = MagicMock()
    handler.rfile = MagicMock()
    handler.headers = MagicMock()

    # Mock the BaseHTTPRequestHandler methods used by _reply
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()

    handler._reply = MagicMock()  # type: ignore
    return handler


# ==========================
# Test Dispatch Function
# ==========================


def test_dispatch_unknown_tool(mock_tools: MagicMock):
    mock_tools.get.return_value = None
    status, msg = dispatch(mock_tools, "unknown", {})
    assert status == HTTPStatus.NOT_FOUND
    assert "unknown tool 'unknown'" in msg


def test_dispatch_invalid_arguments(mock_tools: MagicMock):
    mock_tools.get.return_value = True
    # Provide a schema requiring an argument that we will not pass
    mock_tools.get_schemas.return_value = [
        {
            "function": {
                "name": "test_tool",
                "parameters": {
                    "properties": {"req_arg": {"type": "string"}},
                    "required": ["req_arg"],
                },
            }
        }
    ]
    status, msg = dispatch(mock_tools, "test_tool", {})

    assert status == HTTPStatus.UNPROCESSABLE_ENTITY
    assert "invalid arguments for test_tool" in msg


def test_dispatch_execution_success(mock_tools: MagicMock):
    mock_tools.get.return_value = True

    mock_result = MagicMock()
    mock_result.unwrap.return_value = "success_output"
    mock_tools.execute.return_value = mock_result

    status, msg = dispatch(mock_tools, "test_tool", {})

    assert status == HTTPStatus.OK
    assert msg == "success_output"
    mock_tools.execute.assert_called_once_with("test_tool", {})


def test_dispatch_execution_tool_error(mock_tools: MagicMock):
    mock_tools.get.return_value = True
    mock_tools.execute.side_effect = ToolExecutionError("internal failure")

    status, msg = dispatch(mock_tools, "test_tool", {})

    assert status == HTTPStatus.UNPROCESSABLE_ENTITY
    assert msg == "internal failure"


def test_dispatch_execution_timeout(mock_tools: MagicMock):
    mock_tools.get.return_value = True
    mock_tools.execute.side_effect = TimeoutError("execution took too long")

    status, msg = dispatch(mock_tools, "test_tool", {})

    assert status == HTTPStatus.GATEWAY_TIMEOUT
    assert msg == "execution took too long"


# =====================
# Test await connection
# =====================


@patch("ipsolver.l1_connection_shell.sandbox.ThreadingHTTPServer")
@patch("ipsolver.l1_connection_shell.sandbox.signal.signal")
@patch("ipsolver.l1_connection_shell.sandbox.threading.Thread")
def test_await_connections(
    mock_thread: MagicMock,
    mock_signal: MagicMock,
    mock_server_class: MagicMock,
):
    # Setup mock server instance
    mock_server_instance = MagicMock()
    mock_server_class.return_value = mock_server_instance

    # Run the function; it won't block because serve_forever is mocked
    await_connections()

    # 1. Verify the server was initialized with correct address and handler
    mock_server_class.assert_called_once()
    args, _ = mock_server_class.call_args
    assert args[0][0] == "0.0.0.0"

    # 2. Verify SIGTERM signal handler was registered
    mock_signal.assert_called_once_with(signal.SIGTERM, mock_signal.call_args[0][1])

    # 3. Verify the server loop was started and closed
    mock_server_instance.serve_forever.assert_called_once()
    mock_server_instance.server_close.assert_called_once()

    # 4. Verify the shutdown handler behavior
    shutdown_handler = mock_signal.call_args[0][1]
    shutdown_handler(signal.SIGTERM, None)  # simulate receiving SIGTERM

    # Verify a new thread was spawned to run server.shutdown
    mock_thread.assert_called_once_with(target=mock_server_instance.shutdown)
    mock_thread.return_value.start.assert_called_once()


# ===============================
# Test _Handler methods signaling
# ===============================


def test_handler_reply():
    handler = _Handler.__new__(_Handler)
    handler.wfile = MagicMock()
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()

    handler._reply(HTTPStatus.OK, "test message")  # type: ignore

    handler.send_response.assert_called_once_with(HTTPStatus.OK)
    handler.send_header.assert_any_call("Content-Type", "text/plain")
    handler.send_header.assert_any_call("Content-Length", str(len(b"test message")))
    assert handler.send_header.call_count == 2
    handler.end_headers.assert_called_once()
    handler.wfile.write.assert_called_once_with(b"test message")

    # ============================
    # Test GET Routing
    # ============================


def test_do_GET_health(mock_handler: MagicMock):
    mock_handler.path = "/health"
    mock_handler.do_GET()
    mock_handler._reply.assert_called_once_with(HTTPStatus.OK, "Sandbox is running.")


def test_do_GET_tools(mock_handler: MagicMock):
    mock_handler.path = "/tools"
    mock_handler.tools.get_schemas.return_value = {"tool1": {}}
    mock_handler.do_GET()
    mock_handler._reply.assert_called_once_with(HTTPStatus.OK, '{"tool1": {}}')


def test_do_GET_not_found(mock_handler: MagicMock):
    mock_handler.path = "/invalid_path"
    mock_handler.do_GET()
    mock_handler._reply.assert_called_once_with(HTTPStatus.NOT_FOUND, "not found")


# ============================
# Test POST Routing
# ============================


def test_do_POST_not_found(mock_handler: MagicMock):
    mock_handler.path = "/invalid_path"
    mock_handler.do_POST()
    mock_handler._reply.assert_called_once_with(HTTPStatus.NOT_FOUND, "not found")


@patch("ipsolver.l1_connection_shell.sandbox._parse")
def test_do_POST_bad_json(mock_parse: MagicMock, mock_handler: MagicMock):
    mock_handler.path = "/execute"
    mock_handler.headers = {"Content-Length": "100"}
    mock_parse.side_effect = ValueError("Malformed JSON")

    mock_handler.do_POST()

    mock_handler._reply.assert_called_once_with(
        HTTPStatus.BAD_REQUEST,
        'expected JSON {"name": str, "arguments": object}: Malformed JSON',
    )


@patch("ipsolver.l1_connection_shell.sandbox.dispatch")
@patch("ipsolver.l1_connection_shell.sandbox._parse")
def test_do_POST_success(
    mock_parse: MagicMock, mock_dispatch: MagicMock, mock_handler: MagicMock
):
    mock_handler.path = "/execute"
    mock_handler.headers = {"Content-Length": "100"}

    # Simulate a successfully parsed body
    mock_parse.return_value = ("test_tool", {"arg1": "val1"})

    # Simulate a successful dispatch response
    mock_dispatch.return_value = (HTTPStatus.OK, "execution result")

    mock_handler.do_POST()

    # Verify _parse read the exact content length from rfile
    mock_handler.rfile.read.assert_called_once_with(100)

    # Verify dispatch was called with the correct registry and parsed arguments
    mock_dispatch.assert_called_once_with(
        mock_handler.tools, "test_tool", {"arg1": "val1"}
    )

    # Verify the final reply matches the dispatch result
    mock_handler._reply.assert_called_once_with(HTTPStatus.OK, "execution result")


@pytest.mark.parametrize(
    "body, fragment",
    [
        (b"[1, 2]", "must be a JSON object"),
        (b'{"arguments": {}}', "'name' must be"),
        (b'{"name": "t", "arguments": [1]}', "'arguments' must be an object"),
        (b'{"name": "t", "arguments": "not json"}', "not valid JSON"),
    ],
)
def test_do_POST_wrong_shape_returns_400(
    mock_handler: MagicMock, body: bytes, fragment: str
):
    mock_handler.path = "/execute"
    mock_handler.headers = {"Content-Length": str(len(body))}
    mock_handler.rfile.read.return_value = body

    mock_handler.do_POST()

    code, message = mock_handler._reply.call_args.args
    assert code == HTTPStatus.BAD_REQUEST
    assert fragment in message


@patch("ipsolver.l1_connection_shell.sandbox.traceback.print_exc")
@patch("ipsolver.l1_connection_shell.sandbox.dispatch")
@patch("ipsolver.l1_connection_shell.sandbox._parse")
def test_do_POST_unexpected_error_returns_500(
    mock_parse: MagicMock,
    mock_dispatch: MagicMock,
    mock_print_exc: MagicMock,
    mock_handler: MagicMock,
):
    mock_handler.path = "/execute"
    mock_handler.headers = {"Content-Length": "10"}
    mock_parse.return_value = ("test_tool", {})
    mock_dispatch.side_effect = RuntimeError("boom")

    mock_handler.do_POST()

    mock_print_exc.assert_called_once()
    mock_handler._reply.assert_called_once_with(
        HTTPStatus.INTERNAL_SERVER_ERROR, "internal sandbox error"
    )


def test_dispatch_finds_schema_by_function_name(mock_tools: MagicMock):
    mock_tools.get.return_value = True
    mock_tools.get_schemas.return_value = [
        {"function": {"name": "other_tool", "parameters": {"properties": {}}}},
        {"function": {"name": "test_tool", "parameters": {"properties": {}}}},
    ]
    result = MagicMock()
    result.unwrap.return_value = "ok"
    mock_tools.execute.return_value = result

    status, msg = dispatch(mock_tools, "test_tool", {})

    assert (status, msg) == (HTTPStatus.OK, "ok")
