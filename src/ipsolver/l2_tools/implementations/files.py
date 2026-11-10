"""Tools for reading and writing files within the workspace."""

from pathlib import Path
from typing import Annotated

from pydantic import Field

from ipsolver.defaults import WORKSPACE_PATH

from ._registry import registry


def _resolve_safe_path(requested_path: str) -> Path:
    """Helper to ensure paths stay within WORKSPACE_PATH."""
    workspace = Path(WORKSPACE_PATH).resolve()
    # Resolve the requested path relative to the workspace
    file_path = (workspace / requested_path).resolve()

    if not file_path.is_relative_to(workspace):
        raise PermissionError(
            f"Access denied: '{requested_path}' is outside the workspace."
        )
    return file_path


@registry.register
def read_file(
    path: Annotated[
        str,
        Field(description="The path to the file to read, relative to the workspace."),
    ],
) -> str:
    """Reads contents of a text file in the local workspace."""
    try:
        file_path = _resolve_safe_path(path)
    except PermissionError as e:
        return f"Error: {e}"

    if not file_path.exists():
        return f"Error: File '{path}' does not exist."
    return file_path.read_text(encoding="utf-8")


@registry.register
def write_file(
    path: Annotated[
        str,
        Field(description="The path to the file to write, relative to the workspace."),
    ],
    content: Annotated[str, Field(description="The text to write to the file.")],
) -> str:
    """Writes text in a text file in the local workspace."""
    try:
        file_path = _resolve_safe_path(path)
    except PermissionError as e:
        return f"Error: {e}"

    # Ensure parent directories exist
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return f"Success: File '{path}' written successfully."
