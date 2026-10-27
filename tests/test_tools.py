import pathlib

from ipsolver.l2_tools.implementations import registry

# mock registry for the below testing


def test_schema_generation():
    schemas = registry.get_schemas()
    assert len(schemas) > 0, "Expected registered schemas, got 0"

    # ....


def test_file_tools_execution():
    test_path = "pytest_temp_file.txt"
    test_content = "Hello from pytest automated testing!"

    try:
        # Test write_file
        write_result = registry.execute(
            "write_file", {"path": test_path, "content": test_content}
        ).unwrap_else(lambda: "Write operation failed")

        assert "Success" in write_result

        # Test read_file
        read_result = registry.execute("read_file", {"path": test_path}).unwrap_else(
            lambda: "Read operation failed"
        )
        assert read_result == test_content

    finally:
        # cleanup
        pathlib.Path(test_path).unlink(missing_ok=True)


def test_registry_error_handling():
    error_result = registry.execute("non_existent_tool", {}).unwrap_else(
        lambda: "Tool not found"
    )
    assert "Tool not found" in error_result
