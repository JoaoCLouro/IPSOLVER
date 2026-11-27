import os
import pathlib

import pytest
from jsonschema import validate

from ipsolver.l2_tools.implementations import commands, files, registry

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

_FAILED = object()


def execute_or_failed(name: str, params: dict[str, object]) -> object:
    """Run a tool and return a sentinel when the registry reports a failure."""
    return registry.execute(name, params).unwrap_else(lambda: _FAILED)


# --- schemas -----------------------------------------------------------------------


def test_schema_generation():
    assert len(SCHEMAS) > 0, "Expected registered schemas, got 0"


@pytest.mark.parametrize("schema", SCHEMAS, ids=SCHEMA_IDS)
def test_shape(schema: dict[str, object]) -> None:
    validate(schema, TOOL_SHAPE)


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

    for name in ("read_file", "write_file", "run_command"):
        assert SCHEMA_IDS.count(name) == 1


# --- failures ----------------------------------------------------------------------


def test_registry_reports_unknown_tools():
    assert execute_or_failed("non_existent_tool", {}) is _FAILED


@pytest.mark.parametrize(
    "params",
    [{}, {"invalid_param": 123}, {"path": "partial.txt"}, {"content": "no path"}],
    ids=["empty", "unknown-only", "missing-content", "missing-path"],
)
def test_registry_rejects_bad_parameters_without_side_effects(workspace, params):
    assert execute_or_failed("write_file", params) is _FAILED

    assert list(workspace.iterdir()) == []


# --- tools executed through the registry ------------------------------------------


def test_registry_write_file_execution_success(workspace: pathlib.Path) -> None:
    result = registry.execute(
        "write_file",
        {"path": "pytest_temp_file_write.txt", "content": "Testing write."},
    ).unwrap()

    assert "Success" in result
    assert (workspace / "pytest_temp_file_write.txt").read_text() == "Testing write."


def test_registry_read_file_execution_success(workspace: pathlib.Path) -> None:
    (workspace / "pytest_temp_file_read.txt").write_text("Testing read.")

    result = registry.execute(
        "read_file", {"path": "pytest_temp_file_read.txt"}
    ).unwrap()

    assert result == "Testing read."


def test_registry_returns_tool_errors_as_text(workspace: pathlib.Path) -> None:
    result = registry.execute("read_file", {"path": "../outside.txt"}).unwrap()

    assert result.startswith("Error: Access denied")


@pytest.mark.skipif(os.name == "nt", reason="uses a POSIX shell command")
def test_registry_run_command_execution_success(workspace: pathlib.Path) -> None:
    result = registry.execute(
        "run_command", {"command": "printf 'command works'"}
    ).unwrap()

    assert "Exit Code: 0" in result
    assert "command works" in result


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
