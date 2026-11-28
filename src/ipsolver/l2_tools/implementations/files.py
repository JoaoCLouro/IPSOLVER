"""Tools for reading and writing files within the workspace.

Every path is resolved against the workspace and rejected if it escapes it or
points into '.git' (use the Git tools for that). Expected failures are returned
as 'Error: ...' strings rather than raised. Large results are truncated so they
cannot flood the model's context.
"""

import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Annotated

from pydantic import Field
from rich.console import Console
from rich.markup import escape
from rich.tree import Tree

from ipsolver.defaults import WORKSPACE_PATH, ToolType

from ._registry import registry

MAX_READ_CHARS = 200_000
MAX_LISTED_ENTRIES = 1_000
MAX_TREE_ENTRIES = 500
DEFAULT_TREE_DEPTH = 5
MAX_TREE_DEPTH = 10

# Instruction attached to every tree so the model passes it through unchanged.
_TREE_INSTRUCTION = (
    "If you show the directory structure to the user, copy the code block below "
    "exactly as-is, with no changes, labels, or summary. You may also use it for "
    "your own reasoning."
)


def _workspace() -> Path:
    """Return the resolved workspace root."""
    return Path(WORKSPACE_PATH).resolve()


def _resolve_safe_path(requested_path: str, *, follow_final: bool = True) -> Path:
    """
    Resolve a workspace-relative path and ensure it stays within the workspace.

    An empty path means the workspace root. Absolute paths are accepted only if
    they resolve inside the workspace. Paths inside '.git' are rejected. With
    follow_final=False a symlink in the last component is not followed, so
    callers can act on the link itself (for example, to delete it).

    Raises:
        PermissionError: If the path is outside the workspace or inside '.git'.
        ValueError: If the path contains a null byte.
        OSError: If resolution fails, including symlink loops.
    """
    if "\0" in requested_path:
        raise ValueError("Paths must not contain null bytes.")

    workspace = _workspace()
    candidate = workspace / (requested_path or ".")

    try:
        if follow_final or candidate.name in ("", ".", ".."):
            resolved = candidate.resolve()
        else:
            resolved = candidate.parent.resolve() / candidate.name
    except RuntimeError as exc:  # Symlink loops raise RuntimeError before Python 3.13.
        raise OSError(f"Cannot resolve '{requested_path}' (symlink loop?).") from exc

    if not resolved.is_relative_to(workspace):
        raise PermissionError(
            f"Access denied: '{requested_path}' is outside the workspace."
        )

    if ".git" in resolved.relative_to(workspace).parts:
        raise PermissionError(
            f"Access denied: '{requested_path}' is inside '.git'; use the Git tools."
        )

    return resolved


def _exists(path: Path) -> bool:
    """Return True if path exists, including a broken symlink."""
    return path.is_symlink() or path.exists()


def _write_text(path: Path, content: str) -> None:
    """
    Write UTF-8 text exactly as given (no newline translation).

    Encoding happens first, so an unencodable string changes nothing. An
    existing file is replaced atomically through a temporary file in the same
    directory, keeping its permissions, so a crash cannot leave it half-written.
    """
    data = content.encode("utf-8")

    if not path.exists():
        path.write_bytes(data)
        return

    descriptor, temp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )

    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
        shutil.copymode(path, temp_name)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _walk_entries(
    root: Path, *, files: bool, directories: bool, limit: int
) -> tuple[list[str], bool]:
    """
    List workspace-relative entries under root without following symlinks.

    Skips '.git'. Entries are sorted within each directory.

    Returns:
        The entries (as POSIX-style relative paths) and whether the listing
        was cut off at limit.
    """
    workspace = _workspace()
    found: list[str] = []

    for current, directory_names, file_names in os.walk(root, followlinks=False):
        directory_names[:] = sorted(d for d in directory_names if d != ".git")
        base = Path(current)

        names: list[str] = []
        if directories:
            names.extend(directory_names)
        if files:
            names.extend(sorted(file_names))

        for name in names:
            if len(found) >= limit:
                return found, True
            found.append((base / name).relative_to(workspace).as_posix())

    return found, False


def _list_under(dir_path: str, *, files: bool) -> str:
    """Shared implementation of the two listing tools."""
    kind = "files" if files else "directories"
    prefix = "->" if files else "/"

    try:
        resolved = _resolve_safe_path(dir_path)

        if not resolved.exists():
            return f"Error: Directory '{dir_path}' does not exist."
        if not resolved.is_dir():
            return f"Error: Path '{dir_path}' is not a directory."

        entries, truncated = _walk_entries(
            resolved, files=files, directories=not files, limit=MAX_LISTED_ENTRIES
        )
    except (OSError, ValueError) as e:
        return f"Error: {e}"

    if not entries:
        return f"No {kind} found under '{dir_path}'."

    lines = [f"{prefix} {entry}" for entry in entries]

    if truncated:
        lines.append(
            f"[Truncated at {MAX_LISTED_ENTRIES} entries; list a subdirectory for more.]"
        )

    return "\n".join(lines)


def _add_path_to_tree(
    directory: Path,
    tree: Tree,
    max_depth: int,
    budget: list[int],
    current_depth: int = 0,
) -> None:
    """
    Recursively add entries to a Rich Tree up to max_depth.

    Symlinks are shown but never followed, '.git' is skipped, and budget[0]
    caps the total number of entries added.
    """
    if current_depth >= max_depth:
        return

    try:
        entries = sorted(
            (e for e in directory.iterdir() if e.name != ".git"),
            key=lambda p: (p.is_symlink() or not p.is_dir(), p.name.lower()),
        )
    except OSError:
        tree.add("(unreadable)")
        return

    for entry in entries:
        if budget[0] <= 0:
            tree.add("... (truncated)")
            return

        budget[0] -= 1

        if entry.is_symlink():
            try:
                target = os.readlink(entry)
            except OSError:
                target = "?"
            tree.add(f"🔗 {escape(entry.name)} -> {escape(target)}")
        elif entry.is_dir():
            branch = tree.add(f"📂 {escape(entry.name)}/")
            _add_path_to_tree(entry, branch, max_depth, budget, current_depth + 1)
        else:
            tree.add(f"📄 {escape(entry.name)}")


def _render_tree(directory: Path, max_depth: int) -> str:
    """Build a Rich Tree for directory and return it as plain text (no printing)."""
    max_depth = max(1, min(max_depth, MAX_TREE_DEPTH))

    root_tree = Tree(f"📂 {escape(directory.name)}/")
    _add_path_to_tree(directory, root_tree, max_depth, [MAX_TREE_ENTRIES])

    # A fresh console per call keeps concurrent renders from sharing state.
    console = Console(color_system=None, width=120, emoji=False, highlight=False)

    with console.capture() as capture:
        console.print(root_tree, soft_wrap=True)

    return capture.get()


def _tree_result(tree_text: str) -> str:
    """Wrap a rendered tree in a code fence so the model can pass it through verbatim."""
    body = tree_text.rstrip()

    # Use a fence longer than any backtick run in a file name so names cannot close it.
    longest = max((len(run) for run in re.findall(r"`+", body)), default=0)
    fence = "`" * max(3, longest + 1)

    return f"{_TREE_INSTRUCTION}\n\n{fence}\n{body}\n{fence}"


def _tree_for(path: str, max_depth: int) -> str:
    """Shared implementation of the two tree tools."""
    try:
        resolved = _resolve_safe_path(path)

        if not resolved.exists():
            return f"Error: Path '{path}' does not exist."
        if not resolved.is_dir():
            return f"Error: Path '{path}' is a file, not a directory: {resolved.name}"

        return _tree_result(_render_tree(resolved, max_depth))
    except (OSError, ValueError) as e:
        return f"Error: {e}"


@registry.register(ToolType.FILES)
def read_file(
    path: Annotated[
        str,
        Field(description="The path to the file to read, relative to the workspace."),
    ],
) -> str:
    """Reads contents of a UTF-8 text file in the local workspace.

    Very large files are truncated after a fixed number of characters.
    """
    try:
        file_path = _resolve_safe_path(path)

        if not file_path.exists():
            return f"Error: File '{path}' does not exist."
        if not file_path.is_file():
            return f"Error: Path '{path}' is not a file."

        with file_path.open("r", encoding="utf-8") as handle:
            text = handle.read(MAX_READ_CHARS + 1)
    except UnicodeDecodeError:
        return f"Error: File '{path}' is not valid UTF-8 text."
    except (OSError, ValueError) as e:
        return f"Error: {e}"

    if len(text) > MAX_READ_CHARS:
        return (
            text[:MAX_READ_CHARS]
            + f"\n\n[Truncated: '{path}' is longer than {MAX_READ_CHARS} characters.]"
        )

    return text


@registry.register(ToolType.FILES)
def write_file(
    path: Annotated[
        str,
        Field(description="The path to the file to write, relative to the workspace."),
    ],
    content: Annotated[str, Field(description="The text to write to the file.")],
) -> str:
    """Writes text to a file in the local workspace, creating it (and any missing
    parent directories) or replacing its entire contents if it already exists.
    """
    try:
        file_path = _resolve_safe_path(path)

        if file_path.is_dir():
            return f"Error: Path '{path}' is a directory."

        created = not file_path.exists()

        file_path.parent.mkdir(parents=True, exist_ok=True)
        _write_text(file_path, content)
    except (OSError, ValueError) as e:
        return f"Error: {e}"

    action = "created" if created else "overwritten"
    return f"Success: File '{path}' {action} ({len(content.encode('utf-8'))} bytes)."


@registry.register(ToolType.FILES)
def delete_file(
    path: Annotated[
        str,
        Field(description="The path to the file to delete, relative to the workspace."),
    ],
) -> str:
    """Deletes a file (or a symbolic link, without touching its target) in the local workspace."""
    try:
        file_path = _resolve_safe_path(path, follow_final=False)

        if not _exists(file_path):
            return f"Error: File '{path}' does not exist."
        if not (file_path.is_symlink() or file_path.is_file()):
            return f"Error: Path '{path}' is not a file."

        file_path.unlink()
    except (OSError, ValueError) as e:
        return f"Error: {e}"

    return f"Success: File '{path}' deleted successfully."


@registry.register(ToolType.FILES)
def create_file(
    path: Annotated[
        str,
        Field(description="The path to the file to create, relative to the workspace."),
    ],
) -> str:
    """Creates a new empty file in the local workspace. Fails if it already exists."""
    try:
        file_path = _resolve_safe_path(path)

        if _exists(file_path):
            return f"Error: Path '{path}' already exists."

        file_path.parent.mkdir(parents=True, exist_ok=True)

        # Exclusive creation also guards against a race with another writer.
        with file_path.open("x", encoding="utf-8"):
            pass
    except (OSError, ValueError) as e:
        return f"Error: {e}"

    return f"Success: File '{path}' created successfully."


@registry.register(ToolType.FILES)
def create_directory(
    dir_path: Annotated[
        str,
        Field(
            description="The path to the directory to create, relative to the workspace."
        ),
    ],
) -> str:
    """Creates a new directory (and any missing parents) in the local workspace."""
    try:
        resolved_dir_path = _resolve_safe_path(dir_path)

        if _exists(resolved_dir_path):
            return f"Error: Path '{dir_path}' already exists."

        resolved_dir_path.mkdir(parents=True)
    except (OSError, ValueError) as e:
        return f"Error: {e}"

    return f"Success: Directory '{dir_path}' created successfully."


@registry.register(ToolType.FILES)
def delete_directory(
    dir_path: Annotated[
        str,
        Field(
            description="The path to the directory to delete, relative to the workspace."
        ),
    ],
) -> str:
    """Deletes a directory and everything inside it in the local workspace.

    The workspace root itself cannot be deleted. Symbolic links inside the
    directory are removed without touching their targets.
    """
    try:
        resolved_dir_path = _resolve_safe_path(dir_path, follow_final=False)

        if resolved_dir_path == _workspace():
            return "Error: The workspace root cannot be deleted."
        if not _exists(resolved_dir_path):
            return f"Error: Directory '{dir_path}' does not exist."
        if resolved_dir_path.is_symlink():
            return (
                f"Error: '{dir_path}' is a symbolic link; use delete_file to remove it."
            )
        if not resolved_dir_path.is_dir():
            return f"Error: Path '{dir_path}' is not a directory."

        shutil.rmtree(resolved_dir_path)
    except (OSError, ValueError) as e:
        return f"Error: {e}"

    return f"Success: Directory '{dir_path}' deleted successfully."


@registry.register(ToolType.FILES)
def list_files_under_dir(
    dir_path: Annotated[
        str,
        Field(
            description="The directory path to list files from, relative to the workspace."
        ),
    ],
) -> str:
    """Lists all files under a given directory in the local workspace (skipping '.git').

    Output is capped at a fixed number of entries; list a subdirectory for more.
    """
    return _list_under(dir_path, files=True)


@registry.register(ToolType.FILES)
def list_directories_under_dir(
    dir_path: Annotated[
        str,
        Field(
            description="The directory path to list directories from, relative to the workspace."
        ),
    ],
) -> str:
    """Lists all directories under a given directory in the local workspace (skipping '.git').

    Output is capped at a fixed number of entries; list a subdirectory for more.
    """
    return _list_under(dir_path, files=False)


@registry.register(ToolType.FILES)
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
    return _tree_for(dir_path, DEFAULT_TREE_DEPTH)


@registry.register(ToolType.FILES)
def explore_path(
    path: Annotated[
        str,
        Field(description="The path to show as a tree, relative to the workspace."),
    ],
    max_depth: Annotated[
        int,
        Field(
            ge=1,
            le=MAX_TREE_DEPTH,
            description="The max depth of the tree to display (1 to 10).",
        ),
    ],
) -> str:
    """Returns a pre-formatted tree of the files under a path, up to max_depth levels.

    Use this whenever the user asks to see, show, or explore the directory
    structure at a custom depth. Show the returned tree to the user verbatim in a code block.
    """
    return _tree_for(path, max_depth)
