import enum
import os
from pathlib import Path
from typing import Self

OLLAMA_LOCAL_URL = os.getenv("OLLAMA_LOCAL_URL", "http://ollama:11434")
SANDBOX_LOCAL_URL = os.getenv("SANDBOX_LOCAL_URL", "http://localhost:8080")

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


class ToolType(str, enum.Enum):
    """Enumeration of tool types."""

    GIT = "git"  # Add git recommendation
    FILES = "files"  # Add file recommendation
    COMMANDS = "commands"  # Add general recommendation
    MEMORY = "memory"  # Add memory recommendation


class ToolSubType(str, enum.Enum):
    """
    Enumeration of tools for each tool Type.
    Used for categorizing tools to scope in tool selection and providing recommendations.

    Each member's value is the registered tool name, so ``ToolSubType(name)``
    looks a tool up directly, and each member knows its parent ``tool_type``.
    """

    tool_type: ToolType

    def __new__(cls, value: str, tool_type: ToolType) -> Self:
        member = str.__new__(cls, value)
        member._value_ = value
        member.tool_type = tool_type
        return member

    @classmethod
    def for_type(cls, tool_type: ToolType) -> tuple[ToolSubType, ...]:
        """Return every tool that belongs to the given tool type."""
        return tuple(member for member in cls if member.tool_type is tool_type)

    # --- Git ---------------------------------------------------------------
    INITIALIZE_REPOSITORY = ("initialize_repository", ToolType.GIT)
    GIT_INIT = ("git_init", ToolType.GIT)
    GIT_STATUS = ("git_status", ToolType.GIT)
    GIT_DIFF = ("git_diff", ToolType.GIT)
    GIT_LOG = ("git_log", ToolType.GIT)
    GIT_SHOW = ("git_show", ToolType.GIT)
    GIT_BLAME = ("git_blame", ToolType.GIT)
    GIT_BRANCH_LIST = ("git_branch_list", ToolType.GIT)
    GIT_BRANCH_CREATE = ("git_branch_create", ToolType.GIT)
    GIT_SWITCH = ("git_switch", ToolType.GIT)
    GIT_ADD = ("git_add", ToolType.GIT)
    GIT_UNSTAGE = ("git_unstage", ToolType.GIT)
    GIT_COMMIT = ("git_commit", ToolType.GIT)
    GIT_RESTORE = ("git_restore", ToolType.GIT)
    GIT_REVERT = ("git_revert", ToolType.GIT)
    GIT_MERGE = ("git_merge", ToolType.GIT)
    GIT_CONFLICTS = ("git_conflicts", ToolType.GIT)
    GIT_STASH_SAVE = ("git_stash_save", ToolType.GIT)
    GIT_STASH_LIST = ("git_stash_list", ToolType.GIT)
    GIT_STASH_APPLY = ("git_stash_apply", ToolType.GIT)
    GIT_REMOTE_LIST = ("git_remote_list", ToolType.GIT)
    GIT_FETCH = ("git_fetch", ToolType.GIT)
    GIT_PULL = ("git_pull", ToolType.GIT)
    GIT_PUSH = ("git_push", ToolType.GIT)

    # --- Files -------------------------------------------------------------
    READ_FILE = ("read_file", ToolType.FILES)
    WRITE_FILE = ("write_file", ToolType.FILES)
    CREATE_FILE = ("create_file", ToolType.FILES)
    DELETE_FILE = ("delete_file", ToolType.FILES)
    CREATE_DIRECTORY = ("create_directory", ToolType.FILES)
    DELETE_DIRECTORY = ("delete_directory", ToolType.FILES)
    LIST_FILES_UNDER_DIR = ("list_files_under_dir", ToolType.FILES)
    LIST_DIRECTORIES_UNDER_DIR = ("list_directories_under_dir", ToolType.FILES)
    FILE_SYSTEM_UNDER_DIR = ("file_system_under_dir", ToolType.FILES)
    EXPLORE_PATH = ("explore_path", ToolType.FILES)

    # --- Commands ----------------------------------------------------------
    RUN_COMMAND = ("run_command", ToolType.COMMANDS)

    # --- Memory ------------------------------------------------------------
    REMEMBER = ("remember", ToolType.MEMORY)
    FORGET = ("forget", ToolType.MEMORY)
    RECALL = ("recall", ToolType.MEMORY)
