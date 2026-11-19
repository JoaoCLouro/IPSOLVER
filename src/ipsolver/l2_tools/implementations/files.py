"""Tools for reading and writing files within the workspace."""

from pathlib import Path
from typing import Annotated

from pydantic import Field
from rich.console import Console
from rich.markup import escape
from rich.tree import Tree

from ipsolver.defaults import WORKSPACE_PATH

from ._registry import registry

# Console used only to render trees to plain text (nothing is printed).
_capture_console = Console(color_system=None, width=120)

# Instruction attached to every tree so the model passes it through unchanged.
_TREE_INSTRUCTION = (
    "If you show the directory structure to the user, copy the code block below "
    "exactly as-is, with no changes, labels, or summary. You may also use it for "
    "your own reasoning."
)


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


def _add_path_to_tree(
    directory: Path, tree: Tree, max_depth: int, current_depth: int = 0
) -> None:
    """Recursively adds paths to a Rich Tree up to max_depth."""
    if current_depth >= max_depth:
        return

    try:
        paths = sorted(
            directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
        )
    except PermissionError:
        tree.add("Permission Denied")
        return

    for path in paths:
        if path.is_dir():
            branch = tree.add(f"📂 {escape(path.name)}/")
            _add_path_to_tree(path, branch, max_depth, current_depth + 1)
        else:
            tree.add(f"📄 {escape(path.name)}")


def _render_tree(directory: Path, max_depth: int) -> str:
    """Builds a Rich Tree for `directory` and returns it as plain text (no printing)."""
    root_tree = Tree(f"📂 {escape(directory.name)}/")
    _add_path_to_tree(directory, root_tree, max_depth=max_depth)

    with _capture_console.capture() as capture:
        _capture_console.print(root_tree)
    return capture.get()


def _tree_result(tree_text: str) -> str:
    """Wraps a rendered tree in a code fence so the model can pass it through verbatim."""
    return f"{_TREE_INSTRUCTION}\n\n```\n{tree_text.rstrip()}\n```"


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
def delete_file(
    path: Annotated[
        str,
        Field(description="The path to the file to delete, relative to the workspace."),
    ],
) -> str:
    """Deletes a file in the local workspace."""
    try:
        file_path = _resolve_safe_path(path)
    except PermissionError as e:
        return f"Error: {e}"

    if not file_path.exists():
        return f"Error: File '{path}' does not exist."

    if not file_path.is_file():
        return f"Error: Path '{path}' is not a file."

    file_path.unlink()
    return f"Success: File '{path}' deleted successfully."


@registry.register
def create_file(
    path: Annotated[
        str,
        Field(description="The path to the file to create, relative to the workspace."),
    ],
) -> str:
    """Creates a new file in the local workspace."""
    try:
        file_path = _resolve_safe_path(path)
    except PermissionError as e:
        return f"Error: {e}"

    if file_path.exists():
        return f"Error: File '{path}' already exists."

    # Ensure parent directories exist
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.touch()
    return f"Success: File '{path}' created successfully."


@registry.register
def create_directory(
    dir_path: Annotated[
        str,
        Field(
            description="The path to the directory to create, relative to the workspace."
        ),
    ],
) -> str:
    """Creates a new directory in the local workspace."""
    try:
        resolved_dir_path = _resolve_safe_path(dir_path)
    except PermissionError as e:
        return f"Error: {e}"

    if resolved_dir_path.exists():
        return f"Error: Directory '{dir_path}' already exists."

    resolved_dir_path.mkdir(parents=True, exist_ok=True)
    return f"Success: Directory '{dir_path}' created successfully."


@registry.register
def delete_directory(
    dir_path: Annotated[
        str,
        Field(
            description="The path to the directory to delete, relative to the workspace."
        ),
    ],
) -> str:
    """Deletes a directory in the local workspace."""
    try:
        resolved_dir_path = _resolve_safe_path(dir_path)
    except PermissionError as e:
        return f"Error: {e}"

    if not resolved_dir_path.exists():
        return f"Error: Directory '{dir_path}' does not exist."

    if not resolved_dir_path.is_dir():
        return f"Error: Path '{dir_path}' is not a directory."

    # Remove the directory and its contents
    for child in resolved_dir_path.rglob("*"):
        if child.is_file():
            child.unlink()
        elif child.is_dir():
            child.rmdir()
    resolved_dir_path.rmdir()

    return f"Success: Directory '{dir_path}' deleted successfully."


@registry.register
def list_files_under_dir(
    dir_path: Annotated[
        str,
        Field(
            description="The directory path to list files from, relative to the workspace."
        ),
    ],
) -> str:
    """Lists all files under a given directory in the local workspace."""
    try:
        resolved_dir_path = _resolve_safe_path(dir_path)
    except PermissionError as e:
        return f"Error: {e}"

    if not resolved_dir_path.exists():
        return f"Error: Directory '{dir_path}' does not exist."
    if not resolved_dir_path.is_dir():
        return f"Error: Path '{dir_path}' is not a directory."

    # List all files under the directory
    file_list = [
        f"-> {file.relative_to(WORKSPACE_PATH)}"
        for file in resolved_dir_path.rglob("*")
        if file.is_file()
    ]

    return "\n".join(file_list) if file_list else f"No files found under '{dir_path}'."


@registry.register
def list_directories_under_dir(
    dir_path: Annotated[
        str,
        Field(
            description="The directory path to list directories from, relative to the workspace."
        ),
    ],
) -> str:
    """Lists all directories under a given directory in the local workspace."""
    try:
        resolved_dir_path = _resolve_safe_path(dir_path)
    except PermissionError as e:
        return f"Error: {e}"

    if not resolved_dir_path.exists():
        return f"Error: Directory '{dir_path}' does not exist."
    if not resolved_dir_path.is_dir():
        return f"Error: Path '{dir_path}' is not a directory."

    # List all directories under the directory
    dir_list = [
        f"/ {directory.relative_to(WORKSPACE_PATH)}"
        for directory in resolved_dir_path.rglob("*")
        if directory.is_dir()
    ]

    return (
        "\n".join(dir_list) if dir_list else f"No directories found under '{dir_path}'."
    )


@registry.register
def file_system_under_dir(
    dir_path: Annotated[
        str,
        Field(
            description="The directory path to show the file system of, relative to the workspace."
        ),
    ],
) -> str:
    """Returns the entire file system under a directory as a pre-formatted tree (up to 5 levels deep).

    Use this whenever the user asks to see, show, or list the file system or
    directory structure. Show the returned tree to the user verbatim in a code block.
    """
    try:
        resolved_dir_path = _resolve_safe_path(dir_path)
    except PermissionError as e:
        return f"Error: {e}"

    if not resolved_dir_path.exists():
        return f"Error: Directory '{dir_path}' does not exist."
    if not resolved_dir_path.is_dir():
        return f"Error: Path '{dir_path}' is not a directory."

    return _tree_result(_render_tree(resolved_dir_path, max_depth=5))


@registry.register
def explore_path(
    path: Annotated[
        str,
        Field(description="The path to show as a tree, relative to the workspace."),
    ],
    max_depth: Annotated[
        int,
        Field(description="The max depth of the tree to display."),
    ],
) -> str:
    """Returns a pre-formatted tree of the files under a path, up to max_depth levels.

    Use this whenever the user asks to see, show, or explore the directory
    structure at a custom depth. Show the returned tree to the user verbatim in a code block.
    """
    try:
        file_path = _resolve_safe_path(path)
    except PermissionError as e:
        return f"Error: {e}"

    if not file_path.exists():
        return f"Error: Path '{path}' does not exist."

    if file_path.is_file():
        return f"'{path}' is a file, not a directory: {file_path.name}"

    return _tree_result(_render_tree(file_path, max_depth=max_depth))
