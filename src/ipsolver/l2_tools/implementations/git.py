"""Git tools executed in the configured workspace repository.

Commands run without a shell or interactive Git prompts. Each subprocess has
its own timeout. Failures propagate; merge/revert/stash conflicts remain in the
repository for inspection and manual resolution.
"""

import os
import re
import subprocess
from pathlib import Path

from ipsolver.defaults import WORKSPACE_PATH

from ._registry import registry


def _run_git(
    args: list[str],
    *,  # Every parameter after this must be passed by name
    timeout: int = 15,
    error_type: type[Exception] = RuntimeError,
    literal_paths: bool = False,
) -> str:
    """
    Run a Git subprocess in the workspace without invoking a shell.

    Disable Git's pager, color output, terminal credential prompts, and merge
    message editing. Redact HTTP(S) URL user information from captured output.
    Arguments, including any '--' separators, are forwarded in the given order;
    callers remain responsible for validating their operands.

    Args:
        args: Non-empty list of Git arguments, excluding the executable name.
            Include the subcommand and any command-specific flags or operands.
        timeout: Maximum seconds for this subprocess. Defaults to 15.
        error_type: Exception class raised for a nonzero exit code. Defaults
            to RuntimeError; validators may use ValueError instead.
        literal_paths: Disable Git pathspec expansion so wildcard characters
            in supplied paths are treated literally. Defaults to False.

    Returns:
        Redacted stdout when non-empty, otherwise redacted stderr, with trailing
        newlines removed. Successful commands may return an empty string.

    Raises:
        TimeoutError: If the subprocess exceeds timeout.
        OSError: If Git cannot be started or the workspace cannot be accessed.
        Exception: An instance of error_type if Git exits unsuccessfully,
            containing captured stdout and stderr when available.
    """

    env = os.environ.copy()

    env.update(GIT_TERMINAL_PROMPT="0", GIT_MERGE_AUTOEDIT="no", GIT_EDITOR="true")

    command = ["git", "--no-pager", "-c", "color.ui=false"]

    if literal_paths:
        command.append("--literal-pathspecs")

    try:
        result = subprocess.run(
            [*command, *args],
            cwd=WORKSPACE_PATH,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"Git {args[0]} timed out after {timeout} seconds.") from exc

    stdout = re.sub(r"(https?://)[^/@\s]+@", r"\1[redacted]@", result.stdout)

    stderr = re.sub(r"(https?://)[^/@\s]+@", r"\1[redacted]@", result.stderr)

    if result.returncode != 0:
        details = "\n".join(
            part for part in (stdout.rstrip("\n"), stderr.rstrip("\n")) if part
        )

        raise error_type(details or f"Git {args[0]} failed (exit {result.returncode}).")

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

    Use Git's branch-name rules and reject previous-checkout shorthand such
    as '@{-1}' when Git expands it to a different name. This does not check
    whether the branch exists.

    Args:
        name: Non-empty literal branch name that must not start with '-'.

    Returns:
        None when the name passes validation.

    Raises:
        ValueError: If the name is empty, option-like, invalid under Git's
            rules, or expands to a different branch name.
        TimeoutError: If Git does not finish within 15 seconds.
        OSError: If Git or the workspace cannot be accessed.
    """

    if not name or name.startswith("-"):
        raise ValueError("Provide a non-empty branch name, not a Git option.")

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

    Resolve parent components and symlinks before checking containment.
    Paths need not exist, allowing staging and unstaging of deleted files.
    This does not check whether Git tracks, ignores, or can access each path.

    Args:
        paths: Non-empty list of non-empty workspace-relative paths. Files
            and directories are accepted; absolute paths are rejected.

    Returns:
        None when every path passes validation. The input list is unchanged.

    Raises:
        ValueError: If the list is empty, an entry is empty or absolute, or
            a path resolves outside the workspace, including through a symlink.
        OSError: If filesystem path resolution fails.
    """

    if not paths:
        raise ValueError("Provide at least one workspace-relative path.")

    workspace = Path(WORKSPACE_PATH).resolve()

    for path in paths:
        if not path or Path(path).is_absolute():
            raise ValueError("Provide non-empty workspace-relative paths.")

        if not (workspace / path).resolve().is_relative_to(workspace):
            raise ValueError(f"Path resolves outside the workspace: {path}")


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


@registry.register
def git_init() -> str:
    """
    Initialize a Git repository in the configured workspace.

    Use main as the initial branch for a new repository. Reinitializing an
    existing repository preserves its history and does not switch branches.
    This does not create a commit, configure an author, or add a remote.

    Returns:
        Git's initialization or reinitialization message.

    Raises:
        RuntimeError: If Git cannot initialize the repository.
        TimeoutError: If Git does not finish within 15 seconds.
        OSError: If Git cannot be started or the workspace cannot be accessed.

    Note:
        The workspace directory must already exist. Git failures propagate
        to the caller; HTTP(S) URL credentials are redacted.
    """

    return _run_git(["init", "-b", "main"])


@registry.register
def git_status() -> str:
    """
    Report repository state in plain language alongside raw Git status output.

    A successful result confirms that a Git working tree already exists and
    does not need initialization. A repository with no commits is initialized;
    untracked files are not evidence of a missing repository. This only reads
    state and does not initialize, stage, or commit anything.

    Returns:
        Repository confirmation, current branch or detached HEAD state, commit
        availability, and staged, unstaged, untracked, or conflicted paths.
        Includes the raw porcelain-v2 status output for reference.

    Raises:
        RuntimeError: If Git status fails, for example because the workspace
            is outside a Git working tree or Git denies access.
        TimeoutError: If Git does not finish within 15 seconds.
        OSError: If Git cannot be started or the workspace cannot be accessed.

    Note:
        Uses Git's machine-readable porcelain-v2 branch headers to distinguish
        an initialized repository without commits from an actual Git failure.
    """

    raw = _run_git(["status", "--porcelain=v2", "--branch"])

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


@registry.register
def git_diff(staged: bool = False, base: str = "", head: str = "") -> str:
    """
    Show unstaged, staged, or revision-to-revision changes.

    Args:
        staged: Compare staging against base, or HEAD when base is omitted.
            Otherwise compare working files against staging or the given base.
        base: Optional commit revision for comparison. Paths and revision
            ranges are not accepted.
        head: Optional target commit revision; requires base and excludes staged.

    Returns:
        The requested diff as text, or 'No differences found.' when empty.
        Untracked files are not included.

    Raises:
        ValueError: If comparison arguments conflict or a supplied revision
            starts with '-' or cannot be resolved to a commit.
        RuntimeError: If the diff command fails.
        TimeoutError: If a Git subprocess does not finish within 15 seconds.
        OSError: If Git cannot be started or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 15
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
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

    return _run_git(command) or "No differences found."


@registry.register
def git_log(limit: int = 10) -> str:
    """
    Show recent commits in the workspace repository.

    Read history reachable from HEAD using Git's default ordering and medium
    format. This does not include uncommitted changes or fetch remote history.

    Args:
        limit: Maximum number of commits to return. Defaults to 10 and must
            be greater than zero.

    Returns:
        Commit hashes, authors, dates, and messages with trailing newlines
        removed, or 'No logs found.' if Git succeeds with empty output.

    Raises:
        ValueError: If limit is zero or negative.
        RuntimeError: If Git fails, including when the workspace is not a
            repository or HEAD has no commits yet.
        TimeoutError: If Git does not finish within 15 seconds.
        OSError: If Git cannot be started or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 15
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    if limit <= 0:
        raise ValueError("limit must be greater than zero.")

    return _run_git(["log", "-n", str(limit), "--format=medium"]) or "No logs found."


@registry.register
def git_show(revision: str = "HEAD") -> str:
    """
    Inspect a commit and its changes.

    Resolve the supplied revision to a commit before requesting its metadata
    and patch. Uncommitted working-tree changes are not included.

    Args:
        revision: Commit hash or revision such as HEAD or HEAD~1. Defaults to
            HEAD. Paths, revision ranges, and Git options are not accepted.

    Returns:
        Commit metadata and its patch with trailing newlines removed, or
        'Nothing to show.' if Git succeeds with empty output.

    Raises:
        ValueError: If revision is empty, starts with '-', or cannot be
            resolved to a commit.
        RuntimeError: If the show command fails.
        TimeoutError: If either Git subprocess exceeds 15 seconds.
        OSError: If Git cannot be started or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 15
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    resolved = _resolve_commit(revision)

    return (
        _run_git(["show", "--format=medium", "--patch", resolved, "--"])
        or "Nothing to show."
    )


@registry.register
def git_branch_list(include_remote: bool = False) -> str:
    """
    List branches in the workspace repository.

    Read local branch information without fetching from remotes. Remote-tracking
    branches, when requested, reflect the repository's last fetch.

    Args:
        include_remote: Include remote-tracking branches alongside local branches.

    Returns:
        Branch names with '*' marking the current branch and '+' marking
        branches checked out in other worktrees. Detached HEAD may be shown
        instead of a current branch. Return 'No branches found.' if empty.

    Raises:
        RuntimeError: If Git fails, including when the workspace is not a
            usable repository.
        TimeoutError: If Git does not finish within 15 seconds.
        OSError: If Git cannot be started or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 15
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    command = ["branch", "--list", "--no-color"]

    if include_remote:
        command.append("--all")

    return _run_git(command) or "No branches found."


@registry.register
def git_branch_create(name: str, start_point: str = "HEAD") -> str:
    """
    Create a local branch without switching to it or replacing an existing one.

    Args:
        name: New literal local branch name; options and checkout shorthand
            are not accepted.
        start_point: Commit revision from which to create the branch, defaulting
            to HEAD. Must resolve to a commit; paths and ranges are not accepted.

    Returns:
        A confirmation identifying the created branch.

    Raises:
        ValueError: If the name or starting commit revision is invalid.
        RuntimeError: If creation fails, including when the branch exists.
        TimeoutError: If any Git subprocess exceeds 15 seconds.
        OSError: If Git cannot be started or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 15
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    _validate_branch_name(name)

    resolved = _resolve_commit(start_point)

    _run_git(["branch", "--", name, resolved])

    return f"Created branch '{name}'."


@registry.register
def git_switch(branch: str) -> str:
    """
    Switch to an existing local branch without discarding conflicting changes.

    Disable remote-branch guessing. Git refuses switches that would overwrite
    local changes; non-conflicting changes may carry over to the target branch.

    Args:
        branch: Literal existing local branch name. Options, commit hashes,
            and previous-checkout shorthand are not accepted as substitutes.

    Returns:
        A confirmation identifying the active branch.

    Raises:
        ValueError: If the branch name is invalid or no such local branch exists.
        RuntimeError: If switching fails, including due to conflicting changes
            or the target branch being checked out in another worktree.
        TimeoutError: If any Git subprocess exceeds 15 seconds.
        OSError: If Git cannot be started or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 15
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    _local_branch(branch)

    _run_git(["switch", "--no-guess", "--", branch])

    return f"Active branch is '{branch}'."


@registry.register
def git_add(paths: list[str]) -> str:
    """
    Stage changes for explicitly selected workspace paths.

    Treat paths literally, without Git wildcard or pathspec expansion.
    Selected directories include their contents. Do not force-add ignored files.

    Args:
        paths: Non-empty list of workspace-relative file or directory paths.
            Absolute paths and paths resolving outside the workspace are rejected.

    Returns:
        A confirmation identifying the staged paths.

    Raises:
        ValueError: If paths is empty, contains empty entries or absolute paths,
            or includes a path resolving outside the workspace.
        RuntimeError: If Git fails, including for ignored or unmatched paths.
        TimeoutError: If Git does not finish within 15 seconds.
        OSError: If Git cannot be started or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 15
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    _validate_paths(paths)

    _run_git(["add", "--", *paths], literal_paths=True)

    return f"Staged paths: {', '.join(paths)}"


@registry.register
def git_unstage(paths: list[str]) -> str:
    """
    Remove selected changes from staging while preserving working files.

    Working files are preserved, including on branches without commits. Paths are
    literal and must remain inside the workspace.

    Args:
        paths: Non-empty list of repository-relative paths to unstage.

    Returns:
        A confirmation identifying the unstaged paths.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 15
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    _validate_paths(paths)

    _run_git(["reset", "--", *paths], literal_paths=True)

    return f"Unstaged paths: {', '.join(paths)}"


@registry.register
def git_commit(message: str) -> str:
    """
    Commit the currently staged changes.

    Only the existing index is committed. Git hooks are not bypassed; identity and
    signing configuration must already be usable without interaction.

    Args:
        message: Non-empty commit message. Do not automatically stage other files.

    Returns:
        The new commit identifier and summary.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 120
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    if not message.strip():
        raise ValueError("Provide a non-empty commit message.")

    return _run_git(["commit", "--message", message], timeout=120)


@registry.register
def git_fetch(remote: str = "origin") -> str:
    """
    Fetch remote references without merging into the current branch.

    Only configured remote names are accepted. Fetch does not merge or update working
    files. Network access and any required credentials must already be available.

    Args:
        remote: Configured remote from which to fetch.

    Returns:
        A summary of fetched reference updates.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 180
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    _validate_remote(remote)

    return (
        _run_git(["fetch", "--no-recurse-submodules", "--", remote], timeout=180)
        or f"Fetched '{remote}'."
    )


@registry.register
def git_pull(remote: str, branch: str) -> str:
    """
    Update the current branch from an explicit remote branch using fast-forward only.

    Only configured remotes and literal branch names are accepted. Diverged history is
    rejected; rebasing and automatic stashing are disabled.

    Args:
        remote: Configured remote to fetch from.
        branch: Remote branch to integrate; refuse updates requiring a merge.

    Returns:
        A summary of the fast-forward update or an up-to-date message.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 180
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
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


@registry.register
def git_push(branch: str, remote: str = "origin", set_upstream: bool = False) -> str:
    """
    Push an explicitly selected local branch without force-pushing.

    Only the named existing local branch is pushed to the same remote branch. Force
    pushing, tag following, and mirror mode are disabled.

    Args:
        branch: Local branch to push.
        remote: Configured destination remote.
        set_upstream: Whether to establish tracking for the pushed branch.

    Returns:
        A summary of the remote update.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 180
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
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


@registry.register
def git_restore(paths: list[str], confirmed: bool = False) -> str:
    """
    Discard selected unstaged changes after explicit user confirmation.

    Restores working files from the index without changing staging. The confirmed flag
    must be supplied only after authorization by the calling application; it is not
    itself an approval mechanism.

    Args:
        paths: Non-empty list of repository-relative paths to restore from the index.
        confirmed: Whether the application has verified explicit user confirmation; the
            model alone must not authorize this operation.

    Returns:
        A confirmation identifying the restored paths.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 15
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    if not confirmed:
        raise ValueError("Restoring files requires explicit user confirmation.")

    _validate_paths(paths)

    _run_git(["restore", "--worktree", "--", *paths], literal_paths=True)

    return f"Restored paths from staging: {', '.join(paths)}"


@registry.register
def git_revert(revision: str) -> str:
    """
    Undo a commit by creating a new revert commit.

    Creates a new commit without editing its message. Merge commits are rejected because
    no mainline parameter is available. Conflicts raise RuntimeError and remain
    available for resolution.

    Args:
        revision: Commit to revert. Report conflicts rather than discarding changes.

    Returns:
        The new revert commit summary. Conflicts raise an error.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 120
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    resolved = _resolve_commit(revision)

    parents = _run_git(["rev-list", "--parents", "-n", "1", resolved]).split()

    if len(parents) > 2:
        raise ValueError(
            "Reverting a merge commit requires a mainline choice, which this tool does not support."
        )

    return _run_git(["revert", "--no-edit", resolved], timeout=120)


@registry.register
def git_merge(branch: str) -> str:
    """
    Merge an explicitly selected branch into the current branch.

    Requires an existing local branch. Does not fetch, force-reset, or automatically
    stash. Conflicts raise RuntimeError and remain available for resolution.

    Args:
        branch: Branch to merge. Preserve and report any resulting conflicts.

    Returns:
        A merge result or fast-forward summary. Conflicts raise an error.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 120
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    reference = _local_branch(branch)

    return _run_git(
        ["merge", "--no-edit", "--no-autostash", "--", reference], timeout=120
    )


@registry.register
def git_conflicts() -> str:
    """
    List files with unresolved merge conflicts.

    Reads unmerged index entries without changing files.

    Returns:
        Conflicted repository-relative paths, or a no-conflicts message.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 15
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    output = _run_git(["diff", "--name-only", "--diff-filter=U", "-z", "--"])

    paths = output.rstrip("\0").split("\0") if output else []

    return "\n".join(paths) or "No unresolved conflicts."


@registry.register
def git_stash_save(message: str = "", include_untracked: bool = False) -> str:
    """
    Temporarily save uncommitted changes in a new stash.

    Ignored files are excluded. Stashing changes the index and working tree; it does not
    create a normal branch commit.

    Args:
        message: Optional description of the saved work.
        include_untracked: Include untracked files; ignored files remain excluded.

    Returns:
        The created stash reference, or a no-changes message.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 120
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    command = ["stash", "push"]

    if include_untracked:
        command.append("--include-untracked")

    if message:
        command.extend(["--message", message])

    output = _run_git(command, timeout=120)

    return output or "No changes to stash."


@registry.register
def git_stash_list() -> str:
    """
    List saved stashes without modifying them.

    Lists stash entries without modifying the index or working files.

    Returns:
        Stash references and descriptions, or a no-stashes message.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 15
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    return _run_git(["stash", "list"]) or "No stashes found."


@registry.register
def git_stash_apply(stash: str = "stash@{0}") -> str:
    """
    Apply a saved stash without deleting its entry.

    Accepts only stash@{n} references. Does not drop the stash or restore the original
    staging layout. Conflicts raise RuntimeError and remain available for resolution.

    Args:
        stash: Stash reference to apply. Preserve and report conflicts.

    Returns:
        An application summary. Conflicts raise an error without dropping the stash.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 120
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    if not re.fullmatch(r"stash@\{[0-9]+\}", stash):
        raise ValueError("Provide a stash reference such as stash@{0}.")

    resolved = _resolve_commit(stash)

    return (
        _run_git(["stash", "apply", "--", resolved], timeout=120)
        or f"Applied '{stash}' without deleting it."
    )


@registry.register
def git_remote_list() -> str:
    """
    Inspect configured remote names and URLs.

    HTTP(S) credentials embedded before the host are redacted from captured output.

    Returns:
        Remote names and fetch/push URLs with embedded credentials redacted.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 15
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
    """

    return _run_git(["remote", "--verbose"]) or "No remotes configured."


@registry.register
def git_blame(
    path: str, start_line: int = 1, end_line: int = 0, revision: str = "HEAD"
) -> str:
    """
    Identify the commits responsible for lines in a tracked file.

    Reads committed contents at the chosen revision, not unstaged changes. Paths are
    literal and restricted to the workspace.

    Args:
        path: Repository-relative tracked file path.
        start_line: First line to inspect, numbered from one.
        end_line: Last line to inspect, or zero to continue to the end of the file.
        revision: Revision whose file contents should be inspected.

    Returns:
        Line attribution including commit identifiers, authors, and text.

    Raises:
        ValueError: If an argument fails validation (where applicable).
        RuntimeError: If Git fails; conflict state is preserved when applicable.
        TimeoutError: If a Git subprocess exceeds its timeout.
        OSError: If Git or the workspace cannot be accessed.

    Note:
        Each validation command has a 15-second timeout. The main command uses 15
        seconds.
        Git failures propagate to the caller; HTTP(S) URL credentials are redacted.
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
        )
        or "No lines found."
    )
