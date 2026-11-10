import subprocess

from ipsolver.defaults import WORKSPACE_PATH

from ._registry import registry


@registry.register
def git_status() -> str:
    """
    Show the current branch and changed files in the workspace repository.

    Returns:
        Git status output, including staged and unstaged changes.

    Raises:
        RuntimeError: If the workspace is not a usable Git repository.
        TimeoutError: If Git does not finish within 15 seconds.
    """
    try:
        result = subprocess.run(
            ["git", "status", "--short", "--branch"],
            cwd=WORKSPACE_PATH,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("Git status timed out.") from exc

    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "Git status failed.")

    return result.stdout.strip() or "Working tree is clean."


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
    """
    if head and not base:
        raise ValueError("head requires a base revision")

    if staged and head:
        raise ValueError("staged cannot be combined with head")

    for revision in (base, head):
        if revision.startswith("-"):
            raise ValueError("Revisions must not start with '-'.")

    command = ["git", "--no-pager", "diff"]

    if staged:
        command.append("--staged")

    try:
        for revision in (base, head):
            if not revision:
                continue
            resolved = subprocess.run(
                [
                    "git",
                    "rev-parse",
                    "--verify",
                    "--end-of-options",
                    f"{revision}^{{commit}}",
                ],
                cwd=WORKSPACE_PATH,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if resolved.returncode != 0:
                raise ValueError(
                    f"Cannot resolve commit revision '{revision}': {resolved.stderr.strip()}"
                )
            # Use the resolved ID so revisions cannot become options or path filters.
            command.append(resolved.stdout.strip())

        command.append("--")
        result = subprocess.run(
            command,
            cwd=WORKSPACE_PATH,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("Git diff timed out.") from exc

    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "Git diff failed.")

    return result.stdout.rstrip("\n") or "No differences found."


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
    """
    if limit <= 0:
        raise ValueError("limit must be greater than zero.")

    try:
        result = subprocess.run(
            ["git", "--no-pager", "log", "-n", str(limit), "--format=medium"],
            cwd=WORKSPACE_PATH,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("Git log timed out.") from exc

    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "Git log failed.")

    return result.stdout.rstrip("\n") or "No logs found."


@registry.register
def git_show(revision: str = "HEAD") -> str:
    """
    Inspect a commit and its changes.

    Args:
        revision: Commit identifier or revision to inspect; defaults to HEAD.

    Returns:
        Commit metadata and its patch.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_show is not implemented yet.")


@registry.register
def git_branch_list(include_remote: bool = False) -> str:
    """
    List branches in the workspace repository.

    Args:
        include_remote: Include remote-tracking branches alongside local branches.

    Returns:
        Branch names with the current branch identified.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_branch_list is not implemented yet.")


@registry.register
def git_branch_create(name: str, start_point: str = "HEAD") -> str:
    """
    Create a local branch without switching to it.

    Args:
        name: Name of the new branch.
        start_point: Revision from which to create the branch.

    Returns:
        A confirmation identifying the created branch.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_branch_create is not implemented yet.")


@registry.register
def git_switch(branch: str) -> str:
    """
    Switch the workspace to an existing local branch.

    Args:
        branch: Local branch to check out. Do not discard conflicting local changes.

    Returns:
        A confirmation identifying the active branch.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_switch is not implemented yet.")


@registry.register
def git_add(paths: list[str]) -> str:
    """
    Stage changes for explicitly selected workspace paths.

    Args:
        paths: Non-empty list of repository-relative paths to stage.

    Returns:
        A confirmation identifying the staged paths.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_add is not implemented yet.")


@registry.register
def git_unstage(paths: list[str]) -> str:
    """
    Remove selected changes from staging while preserving working files.

    Args:
        paths: Non-empty list of repository-relative paths to unstage.

    Returns:
        A confirmation identifying the unstaged paths.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_unstage is not implemented yet.")


@registry.register
def git_commit(message: str) -> str:
    """
    Commit the currently staged changes.

    Args:
        message: Non-empty commit message. Do not automatically stage other files.

    Returns:
        The new commit identifier and summary.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_commit is not implemented yet.")


@registry.register
def git_fetch(remote: str = "origin") -> str:
    """
    Fetch remote references without merging into the current branch.

    Args:
        remote: Configured remote from which to fetch.

    Returns:
        A summary of fetched reference updates.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_fetch is not implemented yet.")


@registry.register
def git_pull(remote: str, branch: str) -> str:
    """
    Update the current branch from an explicit remote branch using fast-forward only.

    Args:
        remote: Configured remote to fetch from.
        branch: Remote branch to integrate; refuse updates requiring a merge.

    Returns:
        A summary of the fast-forward update or an up-to-date message.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_pull is not implemented yet.")


@registry.register
def git_push(branch: str, remote: str = "origin", set_upstream: bool = False) -> str:
    """
    Push an explicitly selected local branch without force-pushing.

    Args:
        branch: Local branch to push.
        remote: Configured destination remote.
        set_upstream: Whether to establish tracking for the pushed branch.

    Returns:
        A summary of the remote update.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_push is not implemented yet.")


@registry.register
def git_restore(paths: list[str], confirmed: bool = False) -> str:
    """
    Discard selected unstaged changes after explicit user confirmation.

    Args:
        paths: Non-empty list of repository-relative paths to restore from the index.
        confirmed: Whether the application has verified explicit user confirmation; the model alone must not authorize this operation.

    Returns:
        A confirmation identifying the restored paths.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_restore is not implemented yet.")


@registry.register
def git_revert(revision: str) -> str:
    """
    Undo a commit by creating a new revert commit.

    Args:
        revision: Commit to revert. Report conflicts rather than discarding changes.

    Returns:
        The revert commit identifier or conflict details.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_revert is not implemented yet.")


@registry.register
def git_merge(branch: str) -> str:
    """
    Merge an explicitly selected branch into the current branch.

    Args:
        branch: Branch to merge. Preserve and report any resulting conflicts.

    Returns:
        A merge result, fast-forward summary, or conflict details.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_merge is not implemented yet.")


@registry.register
def git_conflicts() -> str:
    """
    List files with unresolved merge conflicts.

    Returns:
        Conflicted repository-relative paths, or a no-conflicts message.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_conflicts is not implemented yet.")


@registry.register
def git_stash_save(message: str = "", include_untracked: bool = False) -> str:
    """
    Temporarily save uncommitted changes in a new stash.

    Args:
        message: Optional description of the saved work.
        include_untracked: Include untracked files; ignored files remain excluded.

    Returns:
        The created stash reference, or a no-changes message.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_stash_save is not implemented yet.")


@registry.register
def git_stash_list() -> str:
    """
    List saved stashes without modifying them.

    Returns:
        Stash references and descriptions, or a no-stashes message.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_stash_list is not implemented yet.")


@registry.register
def git_stash_apply(stash: str = "stash@{0}") -> str:
    """
    Apply a saved stash without deleting its entry.

    Args:
        stash: Stash reference to apply. Preserve and report conflicts.

    Returns:
        An application summary or conflict details.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_stash_apply is not implemented yet.")


@registry.register
def git_remote_list() -> str:
    """
    Inspect configured remote names and URLs.

    Returns:
        Remote names and fetch/push URLs with embedded credentials redacted.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_remote_list is not implemented yet.")


@registry.register
def git_blame(
    path: str, start_line: int = 1, end_line: int = 0, revision: str = "HEAD"
) -> str:
    """
    Identify the commits responsible for lines in a tracked file.

    Args:
        path: Repository-relative tracked file path.
        start_line: First line to inspect, numbered from one.
        end_line: Last line to inspect, or zero to continue to the end of the file.
        revision: Revision whose file contents should be inspected.

    Returns:
        Line attribution including commit identifiers, authors, and text.

    Raises:
        NotImplementedError: This tool is a placeholder awaiting implementation.
    """
    raise NotImplementedError("git_blame is not implemented yet.")
