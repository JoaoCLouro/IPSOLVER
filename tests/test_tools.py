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
        "write_file", {"invalid_param": 123}
    ).unwrap_else(  # type: ignore (intended behavior for testing)
        lambda: "Invalid parameters"
    )
    assert "Invalid parameters" in invalid_params_result


def test_registry_execution_with_missing_params():
    missing_params_result = registry.execute("write_file", {}).unwrap_else(
        lambda: "Missing parameters"
    )
    assert "Missing parameters" in missing_params_result


def test_registry_write_file_execution_success():
    test_path = "pytest_temp_file_write.txt"
    test_content = "Testing write_file execution."

    try:
        write_result = registry.execute(
            "write_file", {"path": test_path, "content": test_content}
        ).unwrap_else(lambda: "Write operation failed")

        assert "Success" in write_result

        # Verify file content
        with open(test_path, "r") as f:
            content = f.read()
            assert content == test_content

    finally:
        pathlib.Path(test_path).unlink(missing_ok=True)


def test_registry_read_file_execution_success():
    test_path = "pytest_temp_file_read.txt"
    test_content = "Testing read_file execution."

    # Create a temporary file to read
    with open(test_path, "w") as f:
        f.write(test_content)

    try:
        read_result = registry.execute("read_file", {"path": test_path}).unwrap_else(
            lambda: "Read operation failed"
        )
        assert read_result == test_content

    finally:
        pathlib.Path(test_path).unlink(missing_ok=True)


def test_schema_generation():
    schemas = registry.get_schemas()
    assert len(schemas) > 0, "Expected registered schemas, got 0"
