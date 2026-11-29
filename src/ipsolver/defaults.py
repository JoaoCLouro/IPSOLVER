import os
from enum import Enum
from pathlib import Path

OLLAMA_LOCAL_URL = os.getenv("OLLAMA_LOCAL_URL", "http://ollama:11434")
SANDBOX_LOCAL_URL = os.getenv("SANDBOX_LOCAL_URL", "http://localhost:8080")
OPENROUTER_URL = os.getenv("OPENROUTER_URL", "https://openrouter.ai/api/v1")

# mapping of python types to JSON schema types
TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

WORKSPACE_PATH = os.getenv("WORKSPACE_PATH", "/workspace")

ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()),
    Path(os.environ.get("IPSOLVER_ROOT", Path.cwd())),
)

GIT_ALIASES = [
    "directory",
    "dir",
    "files",
    "file",
    "git",
    "commit",
    "push",
    "pull",
    "clone",
    "checkout",
    "branch",
    "merge",
    "rebase",
    "status",
    "log",
    "diff",
    "stage",
    "unstage",
    "reset",
    "fetch",
    "remote",
    "tag",
    "init",
    "config",
    "show",
    "apply",
    "archive",
    "bisect",
    "blame",
    "clean",
    "describe",
    "grep",
    "mv",
    "reflog",
    "revert",
    "shortlog",
    "submodule",
]
FILE_ALIASES = [
    "file",
    "folder",
    "directory",
    "dir",
    "path",
    "workspace",
    "read",
    "write",
    "create",
    "delete",
    "remove",
    "list",
    "content",
    "save",
    "open",
]
MEMORY_ALIASES = ["memory", "store", "retrieve", "remember", "recall"]
COMMAND_ALIASES = ["command", "execute", "run", "shell", "terminal", "bash", "script"]


class ToolType(Enum):
    """Enumeration of tool types."""

    GIT = (
        "Check repository status and diff before committing. Never force-push,"
        " reset --hard, or rewrite shared history without explicit approval."
        " Write clear, atomic commit messages and isolate work on feature"
        " branches."
    )
    FILES = (
        "Read files before modifying them to understand context and conventions."
        " Prefer targeted edits over full-file rewrites, avoid path traversal"
        " outside the workspace, and never delete or overwrite critical files"
        " without confirmation."
    )
    MEMORY = (
        "Retrieve existing context before storing new entries to avoid"
        " duplicates or contradictions. Save only durable, high-signal facts"
        " rather than transient noise, and never persist secrets or credentials."
    )
    COMMAND = (
        "Run non-interactive, idempotent commands with explicit flags and safe"
        " working directories. Validate inputs, quote paths, and avoid"
        " destructive operations (e.g., rm -rf, system-wide changes) unless"
        " explicitly authorized."
    )
    ALL = (
        "Prefer read-only inspection before state-mutating actions. Scope"
        " operations to the workspace, avoid destructive or irreversible"
        " commands without explicit confirmation, and never expose secrets or"
        " credentials."
    )


def tool_type_from_input(input_str: str) -> list[ToolType]:
    """
    Determines the tool type based on the input string.

    Args:
        input_str (str): The input string to analyze.

    Returns:
        list[ToolType]: The corresponding ToolType(s).
    """
    input_lower = input_str.lower()
    counts = {
        ToolType.GIT: sum(alias in input_lower for alias in GIT_ALIASES),
        ToolType.FILES: sum(alias in input_lower for alias in FILE_ALIASES),
        ToolType.MEMORY: sum(alias in input_lower for alias in MEMORY_ALIASES),
        ToolType.COMMAND: sum(alias in input_lower for alias in COMMAND_ALIASES),
    }
    return [
        tool_type
        for tool_type, count in counts.items()
        if count >= max(counts.values())
    ] or [ToolType.ALL]
