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
    "git",
    "repository",
    "repositories",
    "repo",
    "commit",
    "commits",
    "push",
    "pull",
    "clone",
    "checkout",
    "branch",
    "branches",
    "merge",
    "rebase",
    "status",
    "log",
    "logs",
    "diff",
    "diffs",
    "stage",
    "unstage",
    "reset",
    "fetch",
    "remote",
    "remotes",
    "tag",
    "tags",
    "init",
    "config",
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
    "stash",
    "stashes",
    "switch",
    "conflict",
    "conflicts",
]
FILE_ALIASES = [
    "file",
    "files",
    "folder",
    "folders",
    "directory",
    "directories",
    "dir",
    "dirs",
    "path",
    "paths",
    "workspace",
    "read",
    "write",
    "create",
    "edit",
    "modify",
    "inspect",
    "rename",
    "copy",
    "delete",
    "remove",
    "list",
    "content",
    "contents",
    "save",
    "open",
]
MEMORY_ALIASES = [
    "memory",
    "memories",
    "store",
    "retrieve",
    "remember",
    "recall",
    "forget",
]
COMMAND_ALIASES = [
    "command",
    "commands",
    "execute",
    "run",
    "shell",
    "terminal",
    "bash",
    "script",
    "scripts",
]
PROJECT_ALIASES = [
    "project",
    "projects",
    "template",
    "templates",
    "test",
    "tests",
    "junit",
    "unittest",
    "scaffold",
    "scaffolding",
    "bootstrap",
    "boilerplate",
    "maven",
    "mvn",
    "pom",
    "pom.xml",
    "pyproject.toml",
    "package.json",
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
        "Always call setup_project first to scaffold a new Java (Maven), Python,"
        " or JavaScript project from the built-in templates—never create pom.xml,"
        " pyproject.toml, or package.json manually with write_file."
        " Omit path unless the user specifies a project root. The template creates src itself."
        " Use write_project_test to add tests and run_test (not run_command) to execute project tests."
        " When creating a project, include a README.md with setup instructions and a brief description of the project."
        " When creating a project, include a LICENSE file with the appropriate license text."
        " When creating functions or classes, include docstrings that describe their purpose, parameters, and return values."
        " Before creating any function or class with a specific intention, create tests for it first using write_project_test."
        " The tests should cover various scenarios and edge cases."
        " Check you are not reusing existing function or class names in the project before creating new ones."
    )
    ALL = (
        "Prefer read-only inspection before state-mutating actions. Scope"
        " operations to the workspace, avoid destructive or irreversible"
        " commands without explicit confirmation, and never expose secrets or"
        " credentials."
    )


_FILE_REF_RE = re.compile(
    r"(?:^|\s)(?:\.\.?/|[\w-]+/)[\w./-]+|(?<![.\w])(?!node\.js\b)[\w-]+\."
    r"(?:py|js|ts|jsx|tsx|java|md|txt|json|ya?ml|toml|xml|html|css|sh|csv|log|env|ini|cfg|conf|lock)\b",
    re.IGNORECASE,
)


def _count_alias_matches(text: str, aliases: list[str]) -> int:
    """Count distinct aliases appearing as whole tokens (treating '_' as a separator)."""
    return sum(
        bool(re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", text))
        for alias in aliases
    )


def tool_type_from_input(input_str: str) -> list[ToolType]:
    """
    Determines the tool type based on the input string.

    Args:
        input_str (str): The input string to analyze.

    Returns:
        list[ToolType]: The corresponding ToolType(s), or an empty list when no
            tool intent is detected.
    """
    input_lower = input_str.lower()
    file_count = _count_alias_matches(input_lower, FILE_ALIASES)
    if _FILE_REF_RE.search(input_str):
        file_count += 1
    counts = {
        ToolType.GIT: _count_alias_matches(input_lower, GIT_ALIASES),
        ToolType.FILES: file_count,
        ToolType.MEMORY: _count_alias_matches(input_lower, MEMORY_ALIASES),
        ToolType.COMMAND: _count_alias_matches(input_lower, COMMAND_ALIASES),
    }
    best = max(counts.values())
    selected = [
        tool_type for tool_type, count in counts.items() if count and count == best
    ]
    # Project setup can accompany a Git or file operation in the same request.
    has_project_alias = any(
        re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", input_lower)
        for alias in PROJECT_ALIASES
    )
    has_project_lang = bool(
        re.search(
            r"\b(?:java|maven|python|py|javascript|js|node(?:\.?js)?|npm)\b",
            input_lower,
        )
    )
    has_project_noun = bool(
        re.search(
            r"\b(?:application|app|package|library|service|module)\b", input_lower
        )
    )
    has_create_verb = bool(
        re.search(
            r"\b(?:new|create|make|build|setup|set up|initialize|scaffold|generate)\b",
            input_lower,
        )
    )
    has_non_project_target = bool(
        re.search(
            r"\b(?:file|files|script|scripts|folder|directory|dir)\b", input_lower
        )
    )
    if has_project_alias or (
        has_project_lang
        and has_create_verb
        and (has_project_noun or not has_non_project_target)
    ):
        selected.insert(0, ToolType.PROJECT)
    return selected
