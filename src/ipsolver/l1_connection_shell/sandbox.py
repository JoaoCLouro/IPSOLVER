import json
import math
import signal
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import FrameType
from typing import Any

from ipsolver.defaults import SANDBOX_LOCAL_URL, TYPE_MAP
from ipsolver.l2_tools.registry import ToolExecutionError, ToolRegistry

SANDBOX_PORT = SANDBOX_LOCAL_URL.split(":")[-1]  # Extract the port from the URL
MAX_BODY = 100_000  # 100 KB
_lock = threading.Lock()  # To ensure thread safety when executing actions
PY_TYPE: dict[str, type] = {v: k for k, v in TYPE_MAP.items()}

# ==============================
# Basic HTTP connection commands
# ==============================


def await_connections():
    """
    Serves the sandbox container awaiting for connections from the harness.
    Service will be terminated when the container receives a SIGTERM signal.
    """

    # Make sure this method runs on the container's main thread, as signal handling is only allowed in the main thread.
    port = SANDBOX_PORT

    server = ThreadingHTTPServer(("0.0.0.0", int(port)), _Handler)  # type: ignore

    def shutdown_handler(_signum: int, _frame: FrameType | None) -> None:
        threading.Thread(target=server.shutdown).start()

    signal.signal(signal.SIGTERM, shutdown_handler)

    print(f"Sandbox executor listening on 0.0.0.0:{SANDBOX_PORT}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


# ===============================
# Request Processing and Dispatch
# ===============================


def dispatch(tools: ToolRegistry, name: str, args: dict[str, str]) -> tuple[int, str]:
    """
    Dispatches the request to the appropriate action based on the provided name and arguments.

    Args:
        tools (ToolRegistry): The registry containing the available tools.
        name (str): The name of the action to execute.
        args (dict[str, str]): A dictionary of arguments to pass to the action.

    Returns:
        tuple[int, str]: A tuple containing the HTTP status code and the result or error message.

    Raises:
        ToolExecutionError: If the action execution fails due to wrong, missing, or unexpected arguments.
    """
    if tools.get(name) is None:
        return HTTPStatus.NOT_FOUND, f"unknown tool '{name}'."

    try:
        # Argument conversion needs no lock, only the execution does
        call_args = coerce_args(tools.get_schemas()[name], args)  # type: ignore
    except ToolExecutionError as e:  # wrong, missing or unexpected arguments
        return HTTPStatus.UNPROCESSABLE_ENTITY, f"invalid arguments for {name}: {e}"

    try:
        with _lock:
            return HTTPStatus.OK, tools.execute(name, call_args).unwrap()  # type: ignore
    except ToolExecutionError as e:  # the tool ran and reported a failure
        return HTTPStatus.UNPROCESSABLE_ENTITY, str(e)
    except TimeoutError as e:
        return HTTPStatus.GATEWAY_TIMEOUT, str(e)


def _parse(raw: bytes) -> tuple[str, dict[str, object]]:
    """
    Parses the raw bytes of a request into a function name and its arguments.
    Expects the request to be a JSON object with "name" and "arguments" keys.

    Args:
        raw (bytes): The raw bytes of the request.

    Returns:
        tuple[str, dict[str, object]]: A tuple containing the function name and its arguments.

    Raises:
        TypeError: If the request is malformed.
    """
    request = json.loads(raw)
    if not isinstance(request, dict):
        raise TypeError("bad request")
    name = request.get("name")  # type: ignore
    args = request.get("arguments", {})  # type: ignore
    if not isinstance(name, str) or not isinstance(args, dict):
        raise TypeError("bad request")
    return name, args  # type: ignore


def _fail(name: str, json_type: str, value: object) -> ToolExecutionError:
    return ToolExecutionError(
        f"argument '{name}' must be {json_type}, got {repr(value)[:60]}"
    )


def _coerce(name: str, value: object, json_type: str) -> object:
    """Converts one value to the Python type matching its JSON schema type."""
    target = PY_TYPE[json_type]

    if target is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true"

    elif target is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                pass

    elif target is float:
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):
            return float(value)
        if isinstance(value, str):
            try:
                number = float(value.strip())
            except ValueError:
                pass
            else:
                if math.isfinite(number):
                    return number

    elif target is str:
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        if isinstance(value, (list, dict)):
            return json.dumps(value)  # valid JSON text, never Python's repr

    else:  # list or dict, possibly sent as a JSON string
        if isinstance(value, target):
            return value
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except ValueError:
                pass
            else:
                if isinstance(parsed, target):
                    return parsed

    raise _fail(name, json_type, value)


def coerce_args(schema: dict[str, Any], args: dict[str, object]) -> dict[str, object]:
    """
    Checks argument names and converts values to the types the schema declares.
    Every problem found is reported in a single error, so the model can fix its
    call in one round trip.

    Args:
        schema (dict[str, Any]): The JSON schema of the function.
        args (dict[str, object]): A dictionary of arguments to be checked and converted.

    Returns:
        dict[str, object]: A dictionary of arguments with values converted to the types declared in the schema.

    Raises:
        ToolExecutionError: If there are unexpected or missing arguments, or if a value cannot be converted to the expected type.
    """
    params = schema["function"]["parameters"]
    types = {n: spec["type"] for n, spec in params["properties"].items()}
    required = params.get("required", [])
    problems: list[str] = []

    # Check for unexpected arguments and missing required arguments
    if unknown := sorted(set(args) - set(types)):
        problems.append(f"unexpected arguments {unknown}; expected {sorted(types)}")
    # Check for missing required arguments
    if missing := [n for n in required if args.get(n) is None]:
        problems.append(f"missing required arguments {missing}")

    convert: dict[str, object] = {}
    for name, value in args.items():
        if name not in types or value is None:
            # Ignore unexpected arguments and missing required arguments
            continue
        try:
            convert[name] = _coerce(name, value, types[name])
        except ToolExecutionError as e:
            problems.append(str(e))

    if problems:
        raise ToolExecutionError("; ".join(problems))
    # Coerce each argument to the expected type
    return convert


# ============================
# Request handler and executer
# ============================


class _Handler(BaseHTTPRequestHandler):
    """
    A simple HTTP request handler that processes POST requests to execute registered actions.
    """

    def __init__(
        self,
        request: Any,
        client_address: Any,
        server: ThreadingHTTPServer,
        tools: ToolRegistry | None = None,
    ) -> None:
        self.tools = tools if tools is not None else ToolRegistry()
        # Pass all three positional arguments to the parent constructor
        super().__init__(request, client_address, server)

    def _reply(self, code: int, message: str) -> None:
        """
        Sends an HTTP response with the specified status code and message.

        Args:
            code (int): The HTTP status code.
            message (str): The message to send in the response body.
        """
        self.send_response(code)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(message.encode("utf-8"))

    def do_GET(self) -> None:
        """
        Handles GET requests to provide a simple health check response.

        Handles GET requests to provide a simple health check response.
        If the request path is "/health", it responds with a 200 OK status and a message indicating that the sandbox is running.
        If the request path is "/tools", it responds with a 200 OK status and a JSON representation of the registered tools' schemas.
        If the request path is anything else, it responds with a 404 Not Found status.

        Returns:
            None: Sends an HTTP response with the status code and message.

        """
        if self.path == "/health":
            self._reply(HTTPStatus.OK, "Sandbox is running.")

        elif self.path == "/tools":
            self._reply(HTTPStatus.OK, json.dumps(self.tools.get_schemas()))
        # Default response for unrecognized paths
        else:
            self._reply(HTTPStatus.NOT_FOUND, "not found")

    def do_POST(self) -> None:
        """
        Handles POST requests to execute registered actions.
        The request body should be a JSON object containing the action name and its arguments.

        """

        if self.path != "/execute":
            return self._reply(HTTPStatus.NOT_FOUND, "not found")

        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_BODY:
                return self._reply(HTTPStatus.BAD_REQUEST, "Request body too large.")
            name, args = _parse(self.rfile.read(length))
        except ValueError:
            return self._reply(
                HTTPStatus.BAD_REQUEST,
                'expected JSON {"name": str, "arguments": object}',
            )
        self._reply(*dispatch(self.tools, name, args))  # type: ignore
