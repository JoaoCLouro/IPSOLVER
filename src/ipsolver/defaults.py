import os
import re
from enum import Enum
from pathlib import Path

OLLAMA_LOCAL_URL = os.getenv("OLLAMA_LOCAL_URL", "http://ollama:11434")
SANDBOX_LOCAL_URL = os.getenv("SANDBOX_LOCAL_URL", "http://localhost:8080")
OPENROUTER_URL = os.getenv("OPENROUTER_URL", "https://openrouter.ai/api/v1")

OPENROUTER_ROUTING_SUFFIXES = (":nitro", ":floor", ":exacto", ":online")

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
PROJECT_ALIASES = [
    "project",
    "template",
    "test",
    "tests",
    "scaffold",
    "scaffolding",
    "bootstrap",
    "boilerplate",
    "maven",
    "pom",
    "pre-commit",
    "pre-commits",
    "precommit",
    "precommits",
    "pre commit",
    "pre commits",
    "github actions",
    "ci",
    "pipeline",
    "continuous integration",
    "trailing whitespace",
    "trailing spaces",
    "detect private keys",
]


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
    PROJECT = (
        "Use setup_project to scaffold a project or configure pre-commit and"
        "GitHub Actions. Omit path unless the user specifies a project root. The template creates src itself."
        "Use write_project_test to add a test."
        "When creating a project, include a README.md with setup instructions and a brief description of the project."
        "When creating a project, include a LICENSE file with the appropriate license text."
        "When creating functions or classes, include docstrings that describe their purpose, parameters, and return values."
        "Before creating any function or class with a specific intention, create tests for it first using write_project_test."
        "The tests should cover various scenarios and edge cases."
        "Check you are not reusing existing function or class names in the project before creating new ones."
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
        ToolType.COMMAND: sum(
            bool(re.search(rf"\b{alias}", input_lower)) for alias in COMMAND_ALIASES
        ),
    }
    best = max(counts.values())
    selected = [
        tool_type for tool_type, count in counts.items() if count and count == best
    ]
    # Project setup can accompany a Git or file operation in the same request.
    if any(
        re.search(rf"\b{re.escape(alias)}\b", input_lower) for alias in PROJECT_ALIASES
    ) or (
        re.search(r"\b(?:javascript|js|node(?:\.?js)?|npm)\b", input_lower)
        and re.search(r"\b(?:application|app|package)\b", input_lower)
        and re.search(
            r"\b(?:new|create|make|build|setup|set up|initialize)\b", input_lower
        )
    ):
        selected.insert(0, ToolType.PROJECT)
    return selected or [
        tool_type for tool_type in ToolType if tool_type is not ToolType.ALL
    ]
