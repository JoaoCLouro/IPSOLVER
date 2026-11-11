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


def _scan_dir(path: Path, current_depth: int, max_depth: int) -> list[str]:
    """Helper for returning all files within specified max depth recursively"""
    if current_depth > max_depth:
        return [f"{'  ' * current_depth}... (max depth)"]

    result = []
    for p in path.iterdir():
        # Adds current file/folder with indentation
        result.append(
            f"{'  ' * current_depth}[{'DIR' if p.is_dir() else 'FILE'}] {p.name}"
        )

        if p.is_dir():
            result.extend(_scan_dir(p, current_depth + 1, max_depth))

    return result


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


@registry.register
def explore_path(
    path: Annotated[
        str,
        Field(description="The path to list all files from, relative to the workspace"),
    ],
    max_depth: Annotated[
        int,
        Field(
            description="The max depth of exploration to list all files recursively from"
        ),
    ],
) -> str:
    """Returns a recursive list of all the files in the specified path, according to the specified max depth."""
    try:
        file_path = _resolve_safe_path(path)
    except PermissionError as e:
        return f"Error: {e}"

    if not file_path.exists():
        return f"Error: File '{path}' does not exist."

    tree_list = [f"[ROOT] {file_path.name}"] + _scan_dir(file_path, 1, max_depth)
    return "\n".join(tree_list)
