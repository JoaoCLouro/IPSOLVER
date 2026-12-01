import json
import os
import re
import urllib.error
import urllib.request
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
        " GitHub Actions. Omit path unless the user specifies a project root. The template creates src itself. Use write_project_test to add a test."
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


def _supports_tools(item: dict) -> bool:
    return "tools" in (item.get("supported_parameters") or [])


def _is_free(item: dict) -> bool:
    pricing = item.get("pricing") or {}
    try:
        return (
            float(pricing.get("prompt", -1)) == 0.0
            and float(pricing.get("completion", -1)) == 0.0
        )
    except TypeError, ValueError:
        return False


def validate_openrouter_model(
    model: str,
    api_key: str | None = None,
    base_url: str = OPENROUTER_URL,
    timeout: float = 10.0,
) -> bool:
    """Validate whether a tool-capable model ID is available on OpenRouter."""
    candidate = model.strip()
    if not candidate:
        return False
    for suffix in OPENROUTER_ROUTING_SUFFIXES:
        if candidate.endswith(suffix):
            candidate = candidate[: -len(suffix)]
            break

    key = api_key or os.getenv("OPENROUTER_API_KEY")
    endpoint = (
        f"{base_url.rstrip('/')}/models/user"
        if key
        else f"{base_url.rstrip('/')}/models"
    )
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    request = urllib.request.Request(endpoint, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError, TimeoutError, ValueError:
        return False

    available_ids = {
        item.get("id")
        for item in payload.get("data", [])
        if isinstance(item, dict) and item.get("id") and _supports_tools(item)
    }
    return candidate in available_ids


def get_free_openrouter_models(
    api_key: str | None = None,
    base_url: str = OPENROUTER_URL,
    timeout: float = 10.0,
) -> list[str]:
    """Return available free, tool-capable model IDs filtered by user preferences."""
    key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("OPENROUTER_API_KEY is required for /models/user")

    endpoint = f"{base_url.rstrip('/')}/models/user"
    request = urllib.request.Request(
        endpoint,
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError, TimeoutError, ValueError:
        return []

    return [
        item["id"]
        for item in payload.get("data", [])
        if isinstance(item, dict)
        and item.get("id")
        and _is_free(item)
        and _supports_tools(item)
    ]
