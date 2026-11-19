import pathlib

import pytest
from jsonschema import validate

from ipsolver.l2_tools.implementations import registry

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
                "description": {"type": "string"},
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


@pytest.mark.parametrize("schema", registry.get_schemas())
def test_shape(schema: dict[str, object]) -> None:
    validate(schema, TOOL_SHAPE)


def test_registry_error_handling():
    error_result = registry.execute("non_existent_tool", {}).unwrap_else(
        lambda: "Tool not found"
    )
    assert "Tool not found" in error_result


def test_registry_execution_with_invalid_params():
    invalid_params_result = registry.execute(
        "write_file",
        {"invalid_param": 123},  # type: ignore
    ).unwrap_else(lambda: "Invalid parameters")
    assert "Invalid parameters" in invalid_params_result


def test_registry_execution_with_missing_params():
    missing_params_result = registry.execute("write_file", {}).unwrap_else(
        lambda: "Missing parameters"
    )
    assert "Missing parameters" in missing_params_result


def test_registry_write_file_execution_success(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "ipsolver.l2_tools.implementations.files.WORKSPACE_PATH", tmp_path
    )

    test_path = "pytest_temp_file_write.txt"
    test_content = "Testing write_file execution."

    write_result = registry.execute(
        "write_file", {"path": test_path, "content": test_content}
    ).unwrap_else(lambda: "Write operation failed")

    assert "Success" in write_result

    workspace_file = tmp_path / test_path
    assert workspace_file.read_text() == test_content


def test_registry_read_file_execution_success(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "ipsolver.l2_tools.implementations.files.WORKSPACE_PATH", tmp_path
    )

    test_path = "pytest_temp_file_read.txt"
    test_content = "Testing read_file execution."

    workspace_file = tmp_path / test_path
    workspace_file.parent.mkdir(parents=True, exist_ok=True)
    workspace_file.write_text(test_content)

    read_result = registry.execute("read_file", {"path": test_path}).unwrap_else(
        lambda: "Read operation failed"
    )

    assert read_result == test_content


def test_schema_generation():
    schemas = registry.get_schemas()
    assert len(schemas) > 0, "Expected registered schemas, got 0"


def test_purpose_modules_share_registered_tools():
    from ipsolver.l2_tools.implementations import commands, files

    assert registry is files.registry is commands.registry
    assert registry.get("read_file") is files.read_file
    assert registry.get("write_file") is files.write_file
    assert registry.get("run_command") is commands.run_command
    names = [schema["function"]["name"] for schema in registry.get_schemas()]
    for name in ("read_file", "write_file", "run_command"):
        assert names.count(name) == 1


def test_registry_run_command_execution_success(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "ipsolver.l2_tools.implementations.commands.WORKSPACE_PATH", tmp_path
    )

    result = registry.execute(
        "run_command", {"command": "printf 'command works'"}
    ).unwrap()

    assert "Exit Code: 0" in result
    assert "command works" in result


def test_registry_explore_path_execution_success(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "ipsolver.l2_tools.implementations.files.WORKSPACE_PATH", tmp_path
    )

    sub_dir = tmp_path / "subdir"
    sub_dir.mkdir()
    (sub_dir / "nested_file.txt").write_text("hello")
    (tmp_path / "top_file.txt").write_text("world")

    result = registry.execute(
        "explore_path", {"path": ".", "max_depth": 2}
    ).unwrap_else(lambda: "Exploration failed")

    assert "subdir" in result
    assert "top_file.txt" in result
    assert "nested_file.txt" in result


def test_registry_explore_path_max_depth_truncation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "ipsolver.l2_tools.implementations.files.WORKSPACE_PATH", tmp_path
    )

    nested = tmp_path / "dir1" / "dir2"
    nested.mkdir(parents=True)

    result = registry.execute(
        "explore_path", {"path": ".", "max_depth": 1}
    ).unwrap_else(lambda: "Exploration failed")

    # With max_depth=1, dir1 is shown, but dir2 inside it is truncated by `_add_path_to_tree`
    assert "dir1" in result
    assert "dir2" not in result
