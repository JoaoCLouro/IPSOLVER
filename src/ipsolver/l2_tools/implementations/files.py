"""Tools for reading and writing files within the workspace."""

from pathlib import Path
from typing import Annotated

from pydantic import Field
from rich.tree import Tree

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


def _add_path_to_tree(
    directory: Path, tree: Tree, max_depth: int, current_depth: int = 0
) -> None:
    """Recursively adds paths to a Rich Tree up to max_depth."""
    if current_depth >= max_depth:
        return

    try:
        # Sort directories first, then files alphabetically
        paths = sorted(
            directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
        )
    except PermissionError:
        tree.add("[red][Permission Denied][/red]")
        return

    for path in paths:
        if path.is_dir():
            branch = tree.add(f"📂 [bold blue]{path.name}[/bold blue]")
            _add_path_to_tree(path, branch, max_depth, current_depth + 1)
        else:
            tree.add(f"📄 [green]{path.name}[/green]")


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
            description="The directory path to list the file system from, relative to the workspace."
        ),
    ],
) -> str:
    """Lists the entire file system under a given directory in a tree structure."""
    try:
        resolved_dir_path = _resolve_safe_path(dir_path)
    except PermissionError as e:
        return f"Error: {e}"

    if not resolved_dir_path.exists():
        return f"Error: Directory '{dir_path}' does not exist."
    if not resolved_dir_path.is_dir():
        return f"Error: Path '{dir_path}' is not a directory."

    root_tree = Tree(f"📂 {resolved_dir_path.name}")
    _add_path_to_tree(resolved_dir_path, root_tree, max_depth=5)

    from rich.console import Console

    console = Console(color_system=None, width=120)
    with console.capture() as capture:
        console.print(root_tree)
    return capture.get()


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
    """Returns a tree representation of all the files in the specified path, according to max depth."""
    try:
        file_path = _resolve_safe_path(path)
    except PermissionError as e:
        return f"Error: {e}"

    if not file_path.exists():
        return f"Error: File '{path}' does not exist."

    if file_path.is_file():
        return f"📄 {file_path.name}"

    root_tree = Tree(f"📂 {file_path.name}")
    _add_path_to_tree(file_path, root_tree, max_depth=max_depth)

    from rich.console import Console

    console = Console(color_system=None, width=120)
    with console.capture() as capture:
        console.print(root_tree)
    return capture.get()
