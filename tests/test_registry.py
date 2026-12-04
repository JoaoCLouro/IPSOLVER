import importlib
import inspect
import os
import pathlib
from unittest.mock import Mock

import pytest
from jsonschema import validate

from ipsolver.defaults import ToolType
from ipsolver.l2_tools.implementations import commands, files, registry
from ipsolver.l2_tools.registry import (
    ToolExecutionError,
    ToolExecutionResult,
    ToolExecutionSuccess,
    ToolRegistry,
)

# The module object (not the `registry` instance) so func_to_schema can be replaced.
registry_module = importlib.import_module("ipsolver.l2_tools.registry")

SCHEMAS = registry.get_schemas()
SCHEMA_IDS = [schema["function"]["name"] for schema in SCHEMAS]

TOOL_SHAPE: dict[str, object] = {
    "type": "object",
    "required": ["type", "function"],
    "properties": {
        "type": {"const": "function"},
        "function": {
            "type": "object",
            "required": ["name", "description", "parameters"],
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "description": {"type": "string", "minLength": 1},
                "parameters": {
                    "type": "object",
                    "required": ["type", "properties", "required"],
                    "properties": {
                        "type": {"const": "object"},
                        "properties": {"type": "object"},
                        "required": {"type": "array", "items": {"type": "string"}},
                    },
                },
            },
        },
    },
}


# --- helpers for the unit tests ------------------------------------------------------


def echo(text: str) -> str:
    return text


def add(first: int, second: int = 1) -> int:
    return first + second


def returning(value: object):
    def tool() -> object:
        return value

    return tool


def raising(exception: Exception):
    def tool() -> str:
        raise exception

    return tool


@pytest.fixture
def produced(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Replace schema generation with a fake and record every schema it hands out."""
    schemas: list[dict[str, object]] = []

    def fake_func_to_schema(func):
        schema = {"type": "function", "function": {"name": func.__name__}}
        schemas.append(schema)
        return schema

    monkeypatch.setattr(registry_module, "func_to_schema", fake_func_to_schema)
    return schemas


@pytest.fixture
def tools(produced) -> ToolRegistry:
    """A fresh registry, independent of the one the real tools register into."""
    return ToolRegistry()


def names(schemas: list[dict[str, object]]) -> list[str]:
    return [schema["function"]["name"] for schema in schemas]


# --- ToolExecutionResult -----------------------------------------------------------


def test_successful_result_unwraps_to_its_text():
    result = ToolExecutionResult(True, "done")

    assert result.is_success()
    assert isinstance(result.result, ToolExecutionSuccess)
    assert result.unwrap() == "done"


def test_successful_result_never_calls_the_fallback():
    fallback = Mock(return_value="fallback")

    assert ToolExecutionResult(True, "done").unwrap_else(fallback) == "done"
    fallback.assert_not_called()


def test_failed_result_raises_its_error_when_unwrapped():
    result = ToolExecutionResult(False, "Error: it broke")

    assert not result.is_success()
    assert isinstance(result.result, ToolExecutionError)
    with pytest.raises(ToolExecutionError, match="it broke") as raised:
        result.unwrap()
    assert raised.value.get_message() == "Error: it broke"


def test_failed_result_uses_the_fallback():
    fallback = Mock(return_value="fallback")

    assert ToolExecutionResult(False, "Error").unwrap_else(fallback) == "fallback"
    fallback.assert_called_once_with()


# --- registration ----------------------------------------------------------------


def test_register_returns_the_function_unchanged(tools):
    registered = tools.register(ToolType.FILES)(add)

    assert registered is add
    assert inspect.signature(registered) == inspect.signature(add)
    assert registered(2, second=3) == 5


def test_registered_functions_can_be_looked_up_by_name(tools):
    tools.register(ToolType.FILES)(echo)

    assert tools.get("echo") is echo
    assert tools.get("missing") is None


def test_registration_stores_the_generated_schema(tools, produced):
    tools.register(ToolType.FILES)(echo)

    [schema] = produced
    assert tools.get_schemas() == [schema]
    assert tools.get_schemas()[0] is schema
    assert tools.get_schemas_for_tool_type(ToolType.FILES) == [schema]


@pytest.mark.parametrize("tool_type", list(ToolType), ids=lambda t: t.name)
def test_every_tool_type_can_be_registered_under(tools, tool_type):
    # Regression: a type missing from the lookup used to raise KeyError at import time.
    tools.register(tool_type)(echo)

    assert names(tools.get_schemas_for_tool_type(tool_type)) == ["echo"]


def test_schemas_are_filed_only_under_their_own_type(tools):
    tools.register(ToolType.FILES)(echo)
    tools.register(ToolType.COMMAND)(add)

    assert names(tools.get_schemas_for_tool_type(ToolType.FILES)) == ["echo"]
    assert names(tools.get_schemas_for_tool_type(ToolType.COMMAND)) == ["add"]
    assert tools.get_schemas_for_tool_type(ToolType.GIT) == []
    assert names(tools.get_schemas()) == ["echo", "add"]


def test_registration_order_is_preserved(tools):
    tools.register(ToolType.FILES)(echo)
    tools.register(ToolType.FILES)(add)

    assert names(tools.get_schemas_for_tool_type(ToolType.FILES)) == ["echo", "add"]


def test_registries_do_not_share_state(tools):
    other = ToolRegistry()

    tools.register(ToolType.FILES)(echo)

    assert other.get("echo") is None
    assert other.get_schemas() == []
    assert other.get_schemas_for_tool_type(ToolType.FILES) == []


def test_lookup_for_an_unknown_type_is_empty(tools):
    assert tools.get_schemas_for_tool_type("not-a-type") == []  # type: ignore[arg-type]


# --- execution ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [("ok", "ok"), (42, "42"), (None, "None"), (["a"], "['a']")],
)
def test_execute_returns_results_as_text(tools, value, expected):
    tools.register(ToolType.FILES)(returning(value))

    result = tools.execute("tool", {})

    assert result.is_success()
    assert result.unwrap() == expected


def test_execute_passes_arguments_by_name_and_honours_defaults(tools):
    tools.register(ToolType.COMMAND)(add)

    assert tools.execute("add", {"first": 2, "second": 5}).unwrap() == "7"
    assert tools.execute("add", {"second": 5, "first": 1}).unwrap() == "6"
    assert tools.execute("add", {"first": 2}).unwrap() == "3"


def test_execute_reports_unregistered_tools(tools):
    result = tools.execute("non_existent_tool", {})

    assert not result.is_success()
    with pytest.raises(
        ToolExecutionError, match="'non_existent_tool' is not registered"
    ):
        result.unwrap()


@pytest.mark.parametrize(
    "arguments",
    [{}, {"unknown": "x"}, {"text": "x", "extra": "y"}],
    ids=["missing", "unknown-only", "extra"],
)
def test_execute_reports_invalid_arguments(tools, arguments):
    tools.register(ToolType.FILES)(echo)

    result = tools.execute("echo", arguments)

    assert not result.is_success()
    with pytest.raises(ToolExecutionError, match="Invalid arguments for 'echo'"):
        result.unwrap()


@pytest.mark.parametrize(
    "exception",
    [
        OSError("disk failure"),
        PermissionError("permission refused"),
        TimeoutError("took too long"),
        ValueError("bad value"),
        RuntimeError("broken state"),
        KeyError("missing-key"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_execute_turns_expected_tool_failures_into_error_results(tools, exception):
    tools.register(ToolType.COMMAND)(raising(exception))

    result = tools.execute("tool", {})

    assert not result.is_success()
    with pytest.raises(ToolExecutionError) as raised:
        result.unwrap()
    assert "Error executing 'tool'" in str(raised.value)
    assert str(exception) in str(raised.value)


def test_a_failing_tool_does_not_break_later_calls(tools):
    tools.register(ToolType.COMMAND)(raising(ValueError("nope")))
    tools.register(ToolType.FILES)(echo)

    assert not tools.execute("tool", {}).is_success()

    assert tools.execute("echo", {"text": "still works"}).unwrap() == "still works"


# --- known gaps (remove the marker once the behaviour is implemented) -------------


def test_a_bare_decorator_is_rejected_loudly(tools):
    # `@registry.register` without a ToolType silently registers nothing and rebinds
    # the function to the returned decorator, which only fails later and confusingly.
    with pytest.raises(TypeError):
        tools.register(echo)  # type: ignore[arg-type]


def test_registering_the_same_name_twice_is_rejected(tools):
    tools.register(ToolType.FILES)(echo)

    with pytest.raises(ValueError, match="echo"):
        tools.register(ToolType.FILES)(echo)


# --- the real registry: schemas ----------------------------------------------------


def test_schema_generation():
    assert len(SCHEMAS) > 0, "Expected registered schemas, got 0"


@pytest.mark.parametrize("schema", SCHEMAS, ids=SCHEMA_IDS)
def test_shape(schema: dict[str, object]) -> None:
    validate(schema, TOOL_SHAPE)


@pytest.mark.parametrize("schema", SCHEMAS, ids=SCHEMA_IDS)
def test_schemas_omit_redundant_titles(schema: dict[str, object]) -> None:
    parameters = schema["function"]["parameters"]
    assert "title" not in parameters
    for definition in parameters["properties"].values():
        assert "title" not in definition


def test_schema_names_are_unique():
    assert len(SCHEMA_IDS) == len(set(SCHEMA_IDS))


@pytest.mark.parametrize("schema", SCHEMAS, ids=SCHEMA_IDS)
def test_required_parameters_are_declared(schema: dict[str, object]) -> None:
    parameters = schema["function"]["parameters"]

    assert set(parameters["required"]) <= set(parameters["properties"])


@pytest.mark.parametrize("schema", SCHEMAS, ids=SCHEMA_IDS)
def test_every_parameter_is_described_for_the_model(schema: dict[str, object]) -> None:
    properties = schema["function"]["parameters"]["properties"]

    for name, definition in properties.items():
        assert definition.get("description"), f"parameter '{name}' has no description"


@pytest.mark.parametrize("name", SCHEMA_IDS)
def test_every_schema_has_a_callable_implementation(name: str) -> None:
    assert callable(registry.get(name))


def test_purpose_modules_share_registered_tools():
    assert registry is files.registry is commands.registry
    assert registry.get("read_file") is files.read_file
    assert registry.get("write_file") is files.write_file
    assert registry.get("run_command") is commands.run_command


# --- the real registry: tools executed through it ------------------------------------


def test_registry_reports_unknown_tools():
    assert not registry.execute("non_existent_tool", {}).is_success()


@pytest.mark.parametrize(
    "params",
    [{}, {"invalid_param": "123"}, {"path": "partial.txt"}, {"content": "no path"}],
    ids=["empty", "unknown-only", "missing-content", "missing-path"],
)
def test_registry_rejects_bad_parameters_without_side_effects(workspace, params):
    result = registry.execute("write_file", params)

    assert not result.is_success()
    with pytest.raises(ToolExecutionError, match="Invalid arguments for 'write_file'"):
        result.unwrap()
    assert list(workspace.iterdir()) == []


def test_registry_write_file_execution_success(workspace: pathlib.Path) -> None:
    result = registry.execute(
        "write_file",
        {"path": "pytest_temp_file_write.txt", "content": "Testing write."},
    )

    assert result.is_success()
    assert "Success" in result.unwrap()
    assert (workspace / "pytest_temp_file_write.txt").read_text() == "Testing write."


def test_registry_read_file_execution_success(workspace: pathlib.Path) -> None:
    (workspace / "pytest_temp_file_read.txt").write_text("Testing read.")

    result = registry.execute("read_file", {"path": "pytest_temp_file_read.txt"})

    assert result.unwrap() == "Testing read."


def test_tool_level_errors_come_back_as_successful_text(
    workspace: pathlib.Path,
) -> None:
    # The file tools report problems as "Error: ..." text instead of raising, so the
    # registry sees a normal result. The agent loop reads the text, not is_success().
    result = registry.execute("read_file", {"path": "../outside.txt"})

    assert result.is_success()
    assert result.unwrap().startswith("Error: Access denied")


@pytest.mark.skipif(os.name == "nt", reason="uses a POSIX shell command")
def test_registry_run_command_execution_success(workspace: pathlib.Path) -> None:
    result = registry.execute("run_command", {"command": "printf 'command works'"})

    assert "Exit Code: 0" in result.unwrap()
    assert "command works" in result.unwrap()


def test_registry_explore_path_execution_success(workspace: pathlib.Path) -> None:
    sub_dir = workspace / "subdir"
    sub_dir.mkdir()
    (sub_dir / "nested_file.txt").write_text("hello")
    (workspace / "top_file.txt").write_text("world")

    result = registry.execute("explore_path", {"path": ".", "max_depth": 2}).unwrap()

    assert "subdir" in result
    assert "top_file.txt" in result
    assert "nested_file.txt" in result


def test_registry_explore_path_max_depth_truncation(workspace: pathlib.Path) -> None:
    (workspace / "dir1" / "dir2").mkdir(parents=True)

    result = registry.execute("explore_path", {"path": ".", "max_depth": 1}).unwrap()

    # With max_depth=1, dir1 is shown, but dir2 inside it is cut off.
    assert "dir1" in result
    assert "dir2" not in result
