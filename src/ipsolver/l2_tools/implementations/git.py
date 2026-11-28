"""Git tools executed in the configured workspace repository.

Commands run without a shell or interactive Git prompts. Each subprocess has
its own timeout. Git hooks are disabled. Failures propagate; merge/revert/stash
conflicts remain in the repository for inspection and manual resolution.
"""

import os
import re
import subprocess
from pathlib import Path
from typing import Annotated

from pydantic import Field

from ipsolver.defaults import WORKSPACE_PATH, ToolType

from ._registry import registry

_URL_USERINFO = re.compile(r"(https?://)[^/@\s]+@")


def _resolve_in_workspace(path: str, *, follow_final: bool = True) -> Path:
    """
    Resolve a workspace-relative path and require it to stay inside the workspace.

    Parent components, '..' segments and symlinks are resolved before checking
    containment. The path need not exist. With follow_final=False, a symlink in
    the last component is not followed, which matches how Git stages symlinks
    (the link itself, not its target). Anything inside a '.git' directory is
    rejected. The check happens at call time; a symlink changed afterwards is
    not detected (time-of-check/time-of-use).

    Args:
        path: Non-empty workspace-relative path. Absolute paths are rejected.
        follow_final: Whether to resolve a symlink in the final component.

    Returns:
        The resolved absolute path.

    Raises:
        ValueError: If the path is not a non-empty string, contains a null
            byte, is absolute, resolves outside the workspace, or points into
            a '.git' directory.
        OSError: If filesystem path resolution fails, including symlink loops.
    """

    if not isinstance(path, str) or not path.strip():
        raise ValueError("Provide non-empty workspace-relative paths.")

    if "\0" in path:
        raise ValueError("Paths must not contain null bytes.")

    if Path(path).is_absolute():
        raise ValueError("Provide non-empty workspace-relative paths.")

    workspace = Path(WORKSPACE_PATH).resolve()
    candidate = workspace / path

    try:
        if follow_final or candidate.name in ("", ".", ".."):
            resolved = candidate.resolve()
        else:
            resolved = candidate.parent.resolve() / candidate.name
    except RuntimeError as exc:  # Symlink loops raise RuntimeError before Python 3.13.
        raise OSError(f"Cannot resolve path (symlink loop?): {path}") from exc

    if not resolved.is_relative_to(workspace):
        raise ValueError(f"Path resolves outside the workspace: {path}")

    if ".git" in resolved.relative_to(workspace).parts:
        raise ValueError(f"Paths inside '.git' are not allowed: {path}")

    return resolved


def _subcommand(args: list[str]) -> str:
    """
    Return the Git subcommand name from an argument list for error messages.

    Skips leading '-c <config>' pairs and other options.

    Args:
        args: Git arguments excluding the executable name.

    Returns:
        The first non-option argument, or 'command' if there is none.
    """

    skip_next = False

    for arg in args:
        if skip_next:
            skip_next = False
        elif arg == "-c":
            skip_next = True
        elif not arg.startswith("-"):
            return arg

    return "command"


def _run_git(
    args: list[str],
    *,  # Every parameter after this must be passed by name
    timeout: int = 15,
    error_type: type[Exception] = RuntimeError,
    literal_paths: bool = False,
    path: str = ".",
    redact: bool = True,
) -> str:
    """
    Run a Git subprocess in the workspace without invoking a shell.

    Disable Git's pager, color output, hooks, filesystem monitor, terminal
    credential prompts, and merge message editing. Arguments, including any
    '--' separators, are forwarded in the given order; callers remain
    responsible for validating their operands.

    Args:
        args: Non-empty list of Git arguments, excluding the executable name.
            Include the subcommand and any command-specific flags or operands.
        timeout: Maximum seconds for this subprocess. Defaults to 15.
        error_type: Exception class raised for a nonzero exit code. Defaults
            to RuntimeError; validators may use ValueError instead.
        literal_paths: Disable Git pathspec expansion so wildcard characters
            in supplied paths are treated literally. Defaults to False.
        path: Workspace-relative directory to run the command in. It is
            validated to stay inside the workspace. Defaults to the root ('.').
        redact: Redact HTTP(S) URL user information from stdout. Stderr is
            always redacted. Disable for commands that print file contents
            (diff, show, blame, log) so code is not mangled. Defaults to True.

    Returns:
        Stdout when non-empty, otherwise stderr, with trailing newlines
        removed. Successful commands may return an empty string.

    Raises:
        ValueError: If path is absolute or resolves outside the workspace.
        TimeoutError: If the subprocess exceeds timeout.
        OSError: If Git cannot be started or the workspace cannot be accessed.
        Exception: An instance of error_type if Git exits unsuccessfully,
            containing captured stdout and stderr when available.
    """

    cwd = _resolve_in_workspace(path)

    env = os.environ.copy()

    env.update(GIT_TERMINAL_PROMPT="0", GIT_MERGE_AUTOEDIT="no", GIT_EDITOR="true")

    command = [
        "git",
        "--no-pager",
        "-c",
        "color.ui=false",
        "-c",
        f"core.hooksPath={os.devnull}",
        "-c",
        "core.fsmonitor=false",
    ]

    if literal_paths:
        command.append("--literal-pathspecs")

    name = _subcommand(args)

    try:
        result = subprocess.run(
            [*command, *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"Git {name} timed out after {timeout} seconds.") from exc

    stdout = (
        _URL_USERINFO.sub(r"\1[redacted]@", result.stdout) if redact else result.stdout
    )
    stderr = _URL_USERINFO.sub(r"\1[redacted]@", result.stderr)

    if result.returncode != 0:
        details = "\n".join(
            part for part in (stdout.rstrip("\n"), stderr.rstrip("\n")) if part
        )
        raise error_type(details or f"Git {name} failed (exit {result.returncode}).")

    return (stdout or stderr).rstrip("\n")


def _resolve_commit(revision: str) -> str:
    """
    Resolve one revision expression to a full commit object ID.

    Ask Git to verify the revision and peel it to a commit using '^{commit}'.
    Annotated tags pointing to commits are accepted; paths, revision ranges,
    and non-commit objects are rejected. No repository state is changed.

    Args:
        revision: Non-empty revision such as HEAD, HEAD~1, a branch, or a hash.
            Values starting with '-' are rejected before running Git.

    Returns:
        The resolved commit object ID with surrounding whitespace removed.

    Raises:
        ValueError: If revision is empty, starts with '-', or cannot resolve
            to one commit, including in a repository with no commits.
        TimeoutError: If Git does not finish within 15 seconds.
        OSError: If Git or the workspace cannot be accessed.
    """

    if not revision or revision.startswith("-"):
        raise ValueError("Provide a non-empty commit revision, not a Git option.")

    return _run_git(
        ["rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"],
        error_type=ValueError,
    ).strip()


def _validate_branch_name(name: str) -> None:
    """
    Validate a literal local branch name without creating it.

    Use Git's branch-name rules, reject a 'refs/heads/' prefix, and reject
    previous-checkout shorthand such as '@{-1}' when Git expands it to a
    different name. This does not check whether the branch exists.

    Args:
        name: Non-empty literal branch name that must not start with '-'.

    Returns:
        None when the name passes validation.

    Raises:
        ValueError: If the name is empty, option-like, starts with
            'refs/heads/', is invalid under Git's rules, or expands to a
            different branch name.
        TimeoutError: If Git does not finish within 15 seconds.
        OSError: If Git or the workspace cannot be accessed.
    """

    if not name or name.startswith("-"):
        raise ValueError("Provide a non-empty branch name, not a Git option.")

    if name.startswith("refs/heads/"):
        raise ValueError("Provide a bare branch name without the 'refs/heads/' prefix.")

    checked = _run_git(["check-ref-format", "--branch", name], error_type=ValueError)

    if checked != name:
        raise ValueError(f"Invalid literal branch name: {name}")


def _local_branch(branch: str) -> str:
    """
    Require an existing local branch and return its full reference.

    Validate the literal name, then resolve 'refs/heads/<branch>' to a commit.
    Remote-tracking branches are not used as substitutes. This neither fetches
    nor switches branches.

    Args:
        branch: Literal name of a local branch that already has a commit.

    Returns:
        The fully qualified reference 'refs/heads/<branch>'.

    Raises:
        ValueError: If the name is invalid or the local reference cannot
            resolve to a commit.
        TimeoutError: If either validation subprocess exceeds 15 seconds.
        OSError: If Git or the workspace cannot be accessed.
    """

    _validate_branch_name(branch)

    try:
        _resolve_commit(f"refs/heads/{branch}")
    except ValueError as exc:
        raise ValueError(f"Local branch '{branch}' does not exist.") from exc

    return f"refs/heads/{branch}"


def _validate_paths(paths: list[str]) -> None:
    """
    Validate that selected paths resolve within the workspace.

    Resolve parent components and symlinks before checking containment. A
    symlink in the final component is not followed, because Git stages the
    link itself. Paths need not exist, allowing staging and unstaging of
    deleted files. Paths inside '.git' are rejected. This does not check
    whether Git tracks, ignores, or can access each path, and a symlink
    changed after validation is not detected.

    Args:
        paths: Non-empty list of non-empty workspace-relative paths. Files
            and directories are accepted; absolute paths are rejected.

    Returns:
        None when every path passes validation. The input list is unchanged.

    Raises:
        ValueError: If the list is empty, an entry is not a non-empty string,
            contains a null byte, is absolute, or resolves outside the
            workspace (including through a symlinked parent directory) or
            into '.git'.
        OSError: If filesystem path resolution fails, including symlink loops.
    """

    if not paths:
        raise ValueError("Provide at least one workspace-relative path.")

    for path in paths:
        _resolve_in_workspace(path, follow_final=False)


def _validate_remote(remote: str) -> None:
    """
    Require the exact name of a configured Git remote.

    Read remote names from the workspace repository without contacting them.
    Reject arbitrary URLs, filesystem locations, and Git options unless the
    value is itself an accepted configured remote name. This does not verify
    connectivity or credentials.

    Args:
        remote: Non-empty configured remote name that must not start with '-'.

    Returns:
        None when the name appears in Git's configured remote list.

    Raises:
        ValueError: If the name is empty, starts with '-', or is not configured.
        RuntimeError: If Git cannot list the configured remotes.
        TimeoutError: If Git does not finish within 15 seconds.
        OSError: If Git or the workspace cannot be accessed.
    """

    if (
        not remote
        or remote.startswith("-")
        or remote not in _run_git(["remote"]).splitlines()
    ):
        raise ValueError("Provide an existing configured remote name.")


def _local_config_is_set(key: str, path: str) -> bool:
    """
    Report whether a repository-local Git config key has a value.

    Args:
        key: Config key such as 'user.name'.
        path: Workspace-relative directory of the repository.

    Returns:
        True if the key is set in the repository's local config.

    Raises:
        TimeoutError: If Git does not finish within 15 seconds.
        OSError: If Git or the workspace cannot be accessed.
    """

    try:
        return bool(_run_git(["config", "--local", "--get", key], path=path))
    except RuntimeError:
        return False  # Git exits with 1 when the key is unset.


@registry.register(ToolType.GIT)
def initialize_repository(
    path: Annotated[
        str,
        Field(
            description=(
                "Workspace-relative directory to initialize a Git repository in "
                "(created if missing). Defaults to the workspace root ('.')."
            ),
        ),
    ] = ".",
) -> str:
    """
    Initialize a Git repository with 'main' as the initial branch and apply
    optional defaults from the environment.
    Safe to call on an existing repository (preserves history and current branch).
    Sets user.name and user.email from GIT_AUTHOR_NAME / GIT_AUTHOR_EMAIL only
    when those variables are set and the repository has no local value, and adds
    an 'origin' remote from GIT_REMOTE_URL only when that variable is set and
    'origin' does not exist. Existing configuration is never overwritten.
    Does not create commits.
    """

    target = _resolve_in_workspace(path)
    target.mkdir(parents=True, exist_ok=True)

    messages = [_run_git(["init", "-b", "main"], path=path)]

    for key, variable in (
        ("user.name", "GIT_AUTHOR_NAME"),
        ("user.email", "GIT_AUTHOR_EMAIL"),
    ):
        value = os.getenv(variable)

        if value and not _local_config_is_set(key, path):
            _run_git(["config", key, value], path=path)
            messages.append(f"Set {key} from {variable}.")

    remote_url = os.getenv("GIT_REMOTE_URL")

    if remote_url and "origin" not in _run_git(["remote"], path=path).splitlines():
        _run_git(["remote", "add", "origin", remote_url], path=path)
        messages.append("Added remote 'origin'.")

    return "\n".join(messages)


@registry.register(ToolType.GIT)
def git_init() -> str:
    """
    Initialize a new Git repository in the workspace with 'main' as the initial branch.
    Safe to call on an existing repository (preserves history and current branch).
    Does not create commits, configure user identity, or add remotes.
    """

    return _run_git(["init", "-b", "main"])


@registry.register(ToolType.GIT)
def git_status() -> str:
    """
    Read the current repository state, including active branch or detached HEAD,
    current commit, staged changes, unstaged changes, untracked files, and unresolved conflicts.
    Read-only; does not initialize, stage, or modify files.
    """

    raw = _run_git(["status", "--porcelain=v2", "--branch"], redact=False)

    summary = [
        "Git repository detected. It is already initialized; git_init is not needed."
    ]
    changes: list[str] = []

    for line in raw.splitlines():
        if line.startswith("# branch.head "):
            branch = line.removeprefix("# branch.head ")

            if branch == "(detached)":
                summary.append("Detached HEAD: no branch is currently checked out.")
            else:
                summary.append(f"Current branch: {branch}.")

        elif line.startswith("# branch.oid "):
            commit = line.removeprefix("# branch.oid ")

            if commit == "(initial)":
                summary.append(
                    "No commits have been created yet. This is not an initialization error."
                )
            else:
                summary.append(f"Current commit: {commit}.")

        elif line.startswith("? "):
            changes.append(f"Untracked file: {line[2:]}")

        elif line.startswith("u "):
            path = line.split(" ", 10)[10]
            changes.append(f"Unresolved conflict: {path}")

        elif line.startswith(("1 ", "2 ")):
            fields = line.split(" ", 8 if line.startswith("1 ") else 9)
            status = fields[1]
            path = fields[-1]

            if line.startswith("2 "):
                target, _, original = path.partition("\t")
                path = f"{original} -> {target}"

            if status[0] != ".":
                changes.append(f"Staged change ({status[0]}): {path}")

            if status[1] != ".":
                changes.append(f"Unstaged change ({status[1]}): {path}")

    summary.extend(
        changes or ["Working tree is clean: no staged, unstaged, or untracked changes."]
    )
    summary.extend(["", "Raw Git status (porcelain v2):", raw])

    return "\n".join(summary)


@registry.register(ToolType.GIT)
def git_diff(
    staged: Annotated[
        bool,
        Field(
            description=(
                "If True, inspect staged (index) changes against 'base' (or HEAD if 'base' is omitted). "
                "If False, inspect unstaged working-tree changes against staging (or 'base' if provided). "
                "Must be False whenever 'head' is provided."
            )
        ),
    ] = False,
    base: Annotated[
        str,
        Field(
            description=(
                "Optional starting commit revision (e.g., 'HEAD', 'HEAD~1', a branch name, tag, or commit SHA). "
                "Leave empty to diff against the current index or HEAD. "
                "Do not pass file paths or revision ranges like 'A..B'."
            )
        ),
    ] = "",
    head: Annotated[
        str,
        Field(
            description=(
                "Optional target commit revision to compare against 'base' (e.g., 'HEAD', a branch name, or commit SHA). "
                "Requires 'base' to be non-empty and cannot be combined with staged=True. "
                "Do not pass file paths or revision ranges."
            )
        ),
    ] = "",
) -> str:
    """
    Show line-by-line diffs for unstaged changes, staged changes, or between two commits.
    Does not include untracked files.
    """

    if head and not base:
        raise ValueError("head requires a base revision")

    if staged and head:
        raise ValueError("staged cannot be combined with head")

    command = ["diff"]

    if staged:
        command.append("--staged")

    for revision in (base, head):
        if revision:
            command.append(_resolve_commit(revision))

    command.append("--")

    return _run_git(command, redact=False) or "No differences found."


@registry.register(ToolType.GIT)
def git_log(
    limit: Annotated[
        int,
        Field(
            ge=1,
            le=100,
            description="Maximum number of recent commits reachable from HEAD to return (1 to 100).",
        ),
    ] = 10,
) -> str:
    """
    Show recent commit history reachable from HEAD (hashes, authors, dates, and messages).
    Does not show uncommitted changes or fetch from remotes.
    """

    # Field constraints are not enforced on direct calls, so keep the explicit check.
    if limit <= 0:
        raise ValueError("limit must be greater than zero.")

    return (
        _run_git(["log", "-n", str(limit), "--format=medium"], redact=False)
        or "No logs found."
    )


@registry.register(ToolType.GIT)
def git_show(
    revision: Annotated[
        str,
        Field(
            description=(
                "Single commit revision to inspect (e.g., 'HEAD', 'HEAD~1', a branch name, tag, or commit SHA). "
                "Revision ranges (like 'A..B') and file paths are not accepted."
            )
        ),
    ] = "HEAD",
) -> str:
    """
    Inspect the commit metadata and full patch diff of a single commit.
    Does not include uncommitted working-tree changes.
    """

    resolved = _resolve_commit(revision)

    return (
        _run_git(["show", "--format=medium", "--patch", resolved, "--"], redact=False)
        or "Nothing to show."
    )


@registry.register(ToolType.GIT)
def git_branch_list(
    include_remote: Annotated[
        bool,
        Field(
            description=(
                "If True, list both local branches and cached remote-tracking branches (e.g., 'remotes/origin/main'). "
                "If False, list only local branches."
            )
        ),
    ] = False,
) -> str:
    """
    List branches in the repository ('*' marks the current branch).
    Reads local state only; does not fetch from remotes.
    """

    command = ["branch", "--list", "--no-color"]

    if include_remote:
        command.append("--all")

    return _run_git(command) or "No branches found."


@registry.register(ToolType.GIT)
def git_branch_create(
    name: Annotated[
        str,
        Field(
            description=(
                "Exact literal name for the new local branch (e.g., 'feature/login'). "
                "Must not already exist, must not start with '-', and must not include 'refs/heads/' or '@{-1}' shorthand."
            )
        ),
    ],
    start_point: Annotated[
        str,
        Field(
            description=(
                "Single existing commit revision from which to create the branch (e.g., 'HEAD', 'main', or a commit SHA). "
                "Ranges (like 'A..B') and file paths are not accepted."
            )
        ),
    ] = "HEAD",
) -> str:
    """
    Create a new local branch pointing to 'start_point' without switching to it.
    Fails if the branch name already exists.
    """

    _validate_branch_name(name)

    resolved = _resolve_commit(start_point)

    _run_git(["branch", "--", name, resolved])

    return f"Created branch '{name}'."


@registry.register(ToolType.GIT)
def git_switch(
    branch: Annotated[
        str,
        Field(
            description=(
                "Exact name of an existing local branch to check out (e.g., 'main', not 'refs/heads/main' or 'origin/main'). "
                "Commit SHAs, remote-tracking names, and '@{-1}' shorthand are rejected."
            )
        ),
    ],
) -> str:
    """
    Switch the working tree to an existing local branch.
    Aborts safely if uncommitted changes would be overwritten.
    """

    _local_branch(branch)

    _run_git(["switch", "--no-guess", "--", branch])

    return f"Active branch is '{branch}'."


@registry.register(ToolType.GIT)
def git_add(
    paths: Annotated[
        list[str],
        Field(
            min_length=1,
            description=(
                "Non-empty list of workspace-relative file or directory paths to stage (e.g., ['src/app.py', 'tests/']). "
                "Paths are treated literally (wildcards like '*.py' are not expanded). "
                "Absolute paths, paths outside the workspace, and gitignored files are rejected. "
                "If omitted, all files in the workspace will be staged."
            ),
        ),
    ] = ["."],  # noqa: B006 - never mutated
) -> str:
    """
    Stage file or directory changes (including deletions) in the Git index for the next commit.
    """

    _validate_paths(paths)

    _run_git(["add", "--", *paths], literal_paths=True)

    return f"Staged paths: {', '.join(paths)}"


@registry.register(ToolType.GIT)
def git_unstage(
    paths: Annotated[
        list[str],
        Field(
            min_length=1,
            description=(
                "Non-empty list of workspace-relative file or directory paths to remove from staging. "
                "Paths are treated literally (no wildcards). Working-tree file edits are preserved."
            ),
        ),
    ],
) -> str:
    """
    Remove selected paths from the staging area (index) while keeping all edits in the working tree.
    """

    _validate_paths(paths)

    _run_git(["reset", "--", *paths], literal_paths=True)

    return f"Unstaged paths: {', '.join(paths)}"


@registry.register(ToolType.GIT)
def git_commit(
    message: Annotated[
        str,
        Field(
            min_length=10,
            description="Non-empty commit message summarizing the currently staged changes.",
        ),
    ],
) -> str:
    """
    Record a new commit containing all currently staged changes.
    Does not automatically stage modified or untracked files; use git_add and
    git_unstage to control exactly what is staged first.
    Message must be as intelligent and descriptive as possible, as it will be permanently recorded in the repository history.
    """

    if not message.strip():
        raise ValueError("Provide a non-empty commit message.")

    _run_git(["commit", "--no-verify", "--message", message], timeout=300)

    return _run_git(["log", "-1", "--format=Committed %h: %s"], redact=False)


@registry.register(ToolType.GIT)
def git_fetch(
    remote: Annotated[
        str,
        Field(
            description=(
                "Exact name of an already-configured remote to fetch from (e.g., 'origin'). "
                "Raw URLs and local filesystem paths are rejected."
            )
        ),
    ] = "origin",
) -> str:
    """
    Download remote branches and objects from a configured remote without modifying local branches or working files.
    """

    _validate_remote(remote)

    return (
        _run_git(["fetch", "--no-recurse-submodules", "--", remote], timeout=180)
        or f"Fetched '{remote}'."
    )


@registry.register(ToolType.GIT)
def git_pull(
    remote: Annotated[
        str,
        Field(
            description=(
                "Exact name of an already-configured remote to pull from (e.g., 'origin'). "
                "Raw URLs and filesystem paths are rejected."
            )
        ),
    ],
    branch: Annotated[
        str,
        Field(
            description=(
                "Exact name of the branch on the remote to integrate into the current branch (e.g., 'main', not 'origin/main' or 'refs/heads/main')."
            )
        ),
    ],
) -> str:
    """
    Fetch and fast-forward the current local branch from an explicit remote branch.
    Fails without modifying history if the branches have diverged and require a merge or rebase.
    """

    _validate_remote(remote)

    _validate_branch_name(branch)

    return (
        _run_git(
            [
                "pull",
                "--ff-only",
                "--no-rebase",
                "--no-autostash",
                "--no-recurse-submodules",
                "--",
                remote,
                f"refs/heads/{branch}",
            ],
            timeout=180,
        )
        or f"Updated from '{remote}/{branch}'."
    )


@registry.register(ToolType.GIT)
def git_push(
    branch: Annotated[
        str,
        Field(
            description=(
                "Exact name of an existing local branch to push (e.g., 'main', not 'refs/heads/main' or 'origin/main'). "
                "Pushes to the matching branch name on the remote."
            )
        ),
    ],
    remote: Annotated[
        str,
        Field(
            description=(
                "Exact name of an already-configured destination remote (e.g., 'origin'). "
                "Raw URLs and filesystem paths are rejected."
            )
        ),
    ] = "origin",
    set_upstream: Annotated[
        bool,
        Field(
            description="If True, set the remote branch as the upstream tracking branch for this local branch."
        ),
    ] = False,
) -> str:
    """
    Push an existing local branch to the same branch name on a configured remote.
    Never force-pushes; fails if the remote has commits not present locally.
    """

    _validate_remote(remote)

    reference = _local_branch(branch)

    command = [
        "-c",
        f"remote.{remote}.mirror=false",
        "push",
        "--porcelain",
        "--no-force",
        "--no-follow-tags",
        "--recurse-submodules=no",
    ]

    if set_upstream:
        command.append("--set-upstream")

    command.extend(["--", remote, f"{reference}:{reference}"])

    return _run_git(command, timeout=180) or f"Pushed '{branch}' to '{remote}'."


@registry.register(ToolType.GIT)
def git_restore(
    paths: Annotated[
        list[str],
        Field(
            min_length=1,
            description=(
                "Non-empty list of workspace-relative file or directory paths whose unstaged working-tree edits will be permanently discarded. "
                "Paths are treated literally (no wildcards)."
            ),
        ),
    ],
    confirmed: Annotated[
        bool,
        Field(
            description=(
                "DESTRUCTIVE GUARD: Must be False unless the user explicitly confirmed discarding unstaged changes for these exact paths in the immediately preceding turn. "
                "Never set to True autonomously."
            )
        ),
    ] = False,
) -> str:
    """
    Permanently discard unstaged working-tree changes by restoring files from the staging index.
    Requires confirmed=True after explicit user approval.
    """

    if not confirmed:
        raise ValueError("Restoring files requires explicit user confirmation.")

    _validate_paths(paths)

    _run_git(["restore", "--worktree", "--", *paths], literal_paths=True)

    return f"Restored paths from staging: {', '.join(paths)}"


@registry.register(ToolType.GIT)
def git_revert(
    revision: Annotated[
        str,
        Field(
            description=(
                "Single non-merge commit revision to undo (e.g., 'HEAD', 'HEAD~1', or a commit SHA). "
                "Merge commits, revision ranges (like 'A..B'), and file paths are rejected."
            )
        ),
    ],
) -> str:
    """
    Undo a single commit by creating a new inverse commit on the current branch.
    If conflicts occur, leaves conflict markers in the working tree for manual resolution.
    """

    resolved = _resolve_commit(revision)

    parents = _run_git(["rev-list", "--parents", "-n", "1", resolved]).split()

    if len(parents) > 2:
        raise ValueError(
            "Reverting a merge commit requires a mainline choice, which this tool does not support."
        )

    return _run_git(["revert", "--no-edit", resolved], timeout=120)


@registry.register(ToolType.GIT)
def git_merge(
    branch: Annotated[
        str,
        Field(
            description=(
                "Exact name of an existing local branch to merge into the currently checked-out branch "
                "(e.g., 'feature/login', not 'origin/feature/login' or 'refs/heads/feature/login')."
            )
        ),
    ],
) -> str:
    """
    Merge an existing local branch into the current branch without fetching or auto-stashing.
    If conflicts occur, leaves conflict markers in the working tree for manual resolution.
    """

    reference = _local_branch(branch)

    return _run_git(
        ["merge", "--no-edit", "--no-autostash", "--", reference], timeout=120
    )


@registry.register(ToolType.GIT)
def git_conflicts() -> str:
    """
    List workspace-relative paths of all files currently in an unmerged conflict state.
    Read-only; does not modify any files.
    """

    output = _run_git(
        ["diff", "--name-only", "--diff-filter=U", "-z", "--"], redact=False
    )

    paths = output.rstrip("\0").split("\0") if output else []

    return "\n".join(paths) or "No unresolved conflicts."


@registry.register(ToolType.GIT)
def git_stash_save(
    message: Annotated[
        str,
        Field(
            description="Optional short description to label the stash entry (leave empty for Git's default label)."
        ),
    ] = "",
    include_untracked: Annotated[
        bool,
        Field(
            description="If True, include untracked files in the stash in addition to tracked modified/staged files. Gitignored files are always excluded."
        ),
    ] = False,
) -> str:
    """
    Save uncommitted working-tree and staged changes to a new stash entry and clean the working tree.
    """

    command = ["stash", "push"]

    if include_untracked:
        command.append("--include-untracked")

    if message:
        command.extend(["--message", message])

    output = _run_git(command, timeout=120)

    return output or "No changes to stash."


@registry.register(ToolType.GIT)
def git_stash_list() -> str:
    """
    List all saved stash entries with their 'stash@{n}' references and descriptions.
    Read-only; does not modify the stash stack or working tree.
    """

    return _run_git(["stash", "list"]) or "No stashes found."


@registry.register(ToolType.GIT)
def git_stash_apply(
    stash: Annotated[
        str,
        Field(
            pattern=r"^stash@\{\d+\}$",
            description=(
                "Exact stash reference in 'stash@{n}' format (e.g., 'stash@{0}', 'stash@{1}'). "
                "Branch names, commit SHAs, and bare numbers are rejected."
            ),
        ),
    ] = "stash@{0}",
) -> str:
    """
    Apply a saved stash onto the current working tree without removing the stash entry from the stash list.
    """

    if not re.fullmatch(r"stash@\{[0-9]+\}", stash):
        raise ValueError("Provide a stash reference such as stash@{0}.")

    resolved = _resolve_commit(stash)

    return (
        _run_git(["stash", "apply", "--", resolved], timeout=120)
        or f"Applied '{stash}' without deleting it."
    )


@registry.register(ToolType.GIT)
def git_remote_list() -> str:
    """
    List all configured Git remote names and their fetch/push URLs (credentials redacted).
    Read-only.
    """

    return _run_git(["remote", "--verbose"]) or "No remotes configured."


@registry.register(ToolType.GIT)
def git_blame(
    path: Annotated[
        str,
        Field(
            min_length=1,
            description=(
                "Workspace-relative path to a single Git-tracked file (e.g., 'src/main.py'). "
                "Directories, untracked files, and wildcards are not accepted."
            ),
        ),
    ],
    start_line: Annotated[
        int,
        Field(
            ge=1,
            description="First 1-based line number to inspect (inclusive; must be >= 1).",
        ),
    ] = 1,
    end_line: Annotated[
        int,
        Field(
            ge=0,
            description=(
                "Last 1-based line number to inspect (inclusive; must be >= start_line), "
                "or 0 to inspect from start_line through the end of the file."
            ),
        ),
    ] = 0,
    revision: Annotated[
        str,
        Field(
            description=(
                "Single commit revision whose file version to inspect (e.g., 'HEAD', 'HEAD~1', a branch name, or commit SHA). "
                "Does not inspect uncommitted working-tree edits."
            )
        ),
    ] = "HEAD",
) -> str:
    """
    Show line-by-line commit SHA, author, timestamp, and content for a tracked file at a given commit.
    """

    _validate_paths([path])

    if start_line < 1 or end_line < 0 or (end_line and end_line < start_line):
        raise ValueError(
            "Use a positive start line and an end line of zero or at least the start line."
        )

    resolved = _resolve_commit(revision)

    line_range = f"{start_line},{end_line}" if end_line else f"{start_line},"

    return (
        _run_git(
            ["blame", "--date=iso-strict", "-L", line_range, resolved, "--", path],
            literal_paths=True,
            redact=False,
        )
        or "No lines found."
    )
