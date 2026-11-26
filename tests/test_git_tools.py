import inspect
import os
import subprocess
from pathlib import Path

import pytest

from ipsolver.l2_tools.implementations import git

posix_only = pytest.mark.skipif(
    os.name == "nt", reason="needs POSIX symlinks, permissions or shell scripts"
)


def run_git_at(path: Path, *args: str) -> str:
    """Run setup and verification commands against a temporary repository."""
    result = subprocess.run(
        ["git", *args], cwd=path, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


@pytest.fixture
def repository(workspace: Path) -> Path:
    """A repository with one commit, a different staged version and a third working version."""
    run_git_at(workspace, "init", "-b", "main")
    run_git_at(workspace, "config", "user.name", "Test User")
    run_git_at(workspace, "config", "user.email", "test@example.invalid")

    example = workspace / "example.txt"
    example.write_text("original\n")
    run_git_at(workspace, "add", "example.txt")
    run_git_at(workspace, "commit", "-m", "Initial")
    example.write_text("staged\n")
    run_git_at(workspace, "add", "example.txt")
    example.write_text("working\n")
    return workspace


# --- init and initialize_repository ---------------------------------------------


def test_git_init_creates_repository_with_main_branch(workspace):
    assert git.git_init()
    assert (workspace / ".git").is_dir()
    assert run_git_at(workspace, "rev-parse", "--is-inside-work-tree") == "true"
    assert run_git_at(workspace, "symbolic-ref", "--short", "HEAD") == "main"
    assert run_git_at(workspace, "ls-files") == ""


def test_git_init_preserves_existing_history_and_branch(repository):
    head = run_git_at(repository, "rev-parse", "HEAD")

    git.git_init()

    assert run_git_at(repository, "rev-parse", "HEAD") == head
    assert run_git_at(repository, "branch", "--show-current") == "main"


def test_initialize_repository_creates_missing_directories(workspace):
    git.initialize_repository("nested/project")

    project = workspace / "nested" / "project"
    assert (project / ".git").is_dir()
    assert run_git_at(project, "symbolic-ref", "--short", "HEAD") == "main"


def test_initialize_repository_applies_environment_defaults(workspace, monkeypatch):
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Env User")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "env@example.invalid")
    monkeypatch.setenv("GIT_REMOTE_URL", "https://example.invalid/repo.git")

    git.initialize_repository()

    assert run_git_at(workspace, "config", "--local", "user.name") == "Env User"
    assert (
        run_git_at(workspace, "config", "--local", "user.email")
        == "env@example.invalid"
    )
    assert (
        run_git_at(workspace, "remote", "get-url", "origin")
        == "https://example.invalid/repo.git"
    )


def test_initialize_repository_never_overwrites_existing_settings(
    workspace, monkeypatch
):
    run_git_at(workspace, "init", "-b", "main")
    run_git_at(workspace, "config", "user.name", "Existing")
    run_git_at(workspace, "config", "user.email", "existing@example.invalid")
    run_git_at(workspace, "remote", "add", "origin", "https://example.invalid/old.git")
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Env User")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "env@example.invalid")
    monkeypatch.setenv("GIT_REMOTE_URL", "https://example.invalid/new.git")

    git.initialize_repository()
    git.initialize_repository()  # Calling it again must also succeed.

    assert run_git_at(workspace, "config", "--local", "user.name") == "Existing"
    assert (
        run_git_at(workspace, "config", "--local", "user.email")
        == "existing@example.invalid"
    )
    assert (
        run_git_at(workspace, "remote", "get-url", "origin")
        == "https://example.invalid/old.git"
    )


def test_initialize_repository_without_environment_adds_nothing(workspace, monkeypatch):
    for variable in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_REMOTE_URL"):
        monkeypatch.delenv(variable, raising=False)

    git.initialize_repository()

    unset = subprocess.run(
        ["git", "config", "--local", "--get", "user.name"],
        cwd=workspace,
        capture_output=True,
        check=False,
    )
    assert unset.returncode == 1
    assert run_git_at(workspace, "remote") == ""


@pytest.mark.parametrize("target", ["../escape", ".git", "ABSOLUTE"])
def test_initialize_repository_rejects_unsafe_paths(workspace, outside, target):
    path = str(outside / "repo") if target == "ABSOLUTE" else target

    with pytest.raises(ValueError):
        git.initialize_repository(path)

    assert not (workspace.parent / "escape").exists()
    assert not (outside / "repo").exists()


# --- read-only tools ---------------------------------------------------------------


def test_git_diff_distinguishes_working_and_staged_changes(repository):
    assert "+working" in git.git_diff()
    assert "+staged" in git.git_diff(staged=True)
    assert "+working" in git.git_diff(base="HEAD")
    assert "+staged" in git.git_diff(staged=True, base="HEAD")
    assert git.git_diff(base="HEAD", head="HEAD") == "No differences found."


@pytest.mark.parametrize(
    "revision", ["--stat", "example.txt", "missing-revision", "HEAD..HEAD"]
)
def test_git_diff_rejects_options_paths_and_invalid_revisions(repository, revision):
    with pytest.raises(ValueError):
        git.git_diff(base=revision)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"head": "HEAD"}, "head requires a base"),
        ({"staged": True, "base": "HEAD", "head": "HEAD"}, "staged cannot be combined"),
    ],
)
def test_git_diff_rejects_conflicting_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        git.git_diff(**arguments)


def test_git_log_limits_history_and_includes_commit_details(repository):
    run_git_at(repository, "commit", "--allow-empty", "-m", "Second commit")

    latest = git.git_log(limit=1)
    assert "Second commit" in latest
    assert "Initial" not in latest
    assert "Author: Test User <test@example.invalid>" in latest
    assert "Date:" in latest
    assert "Initial" in git.git_log(limit=2)


@pytest.mark.parametrize("limit", [0, -1])
def test_git_log_rejects_nonpositive_limits(limit):
    with pytest.raises(ValueError, match="greater than zero"):
        git.git_log(limit=limit)


def test_git_show_returns_metadata_and_committed_patch(repository):
    output = git.git_show()

    assert "Author: Test User <test@example.invalid>" in output
    assert "Initial" in output
    assert "diff --git a/example.txt b/example.txt" in output
    assert "+original" in output
    assert "+staged" not in output
    assert "+working" not in output


@pytest.mark.parametrize(
    "revision", ["", "--stat", "example.txt", "missing-revision", "HEAD..HEAD"]
)
def test_git_show_rejects_invalid_revisions(repository, revision):
    with pytest.raises(ValueError):
        git.git_show(revision)


def test_content_commands_do_not_mangle_urls_in_file_contents(repository):
    line = "see http://user@host.invalid/path for details"
    (repository / "notes.txt").write_text(line + "\n")
    run_git_at(repository, "add", "notes.txt")

    assert line in git.git_diff(staged=True)

    run_git_at(repository, "commit", "-m", "Add notes")

    assert line in git.git_show()
    assert line in git.git_blame("notes.txt")


def test_remote_list_redacts_url_credentials(repository):
    run_git_at(
        repository,
        "remote",
        "add",
        "private",
        "https://user:secret@example.invalid/repo.git",
    )

    output = git.git_remote_list()

    assert "user:secret" not in output
    assert "[redacted]@example.invalid" in output


def test_git_branch_list_marks_current_and_controls_remote_visibility(repository):
    current = run_git_at(repository, "branch", "--show-current")
    run_git_at(repository, "branch", "feature-example")
    run_git_at(repository, "update-ref", "refs/remotes/origin/remote-example", "HEAD")
    run_git_at(repository, "config", "color.branch", "always")

    local = git.git_branch_list()
    assert f"* {current}" in local
    assert "feature-example" in local
    assert "remote-example" not in local
    assert "\x1b[" not in local

    everything = git.git_branch_list(include_remote=True)
    assert "remotes/origin/remote-example" in everything
    assert f"* {current}" in everything
    assert "\x1b[" not in everything


# --- branches ----------------------------------------------------------------------


def test_git_branch_create_does_not_switch_and_refuses_existing(repository):
    original = run_git_at(repository, "branch", "--show-current")

    assert "Created branch 'new-feature'" in git.git_branch_create("new-feature")
    assert run_git_at(repository, "branch", "--show-current") == original
    with pytest.raises(RuntimeError):
        git.git_branch_create("new-feature")

    assert "Active branch is 'new-feature'" in git.git_switch("new-feature")
    assert run_git_at(repository, "branch", "--show-current") == "new-feature"
    assert (repository / "example.txt").read_text() == "working\n"


@pytest.mark.parametrize(
    "name", ["", "--force", "bad name", "@{-1}", "refs/heads/feature"]
)
def test_branch_operations_reject_invalid_names(repository, name):
    with pytest.raises(ValueError):
        git.git_branch_create(name)
    with pytest.raises(ValueError):
        git.git_switch(name)


@pytest.mark.parametrize(
    "revision", ["", "--force", "example.txt", "missing", "HEAD..HEAD"]
)
def test_branch_create_rejects_invalid_start_points(repository, revision):
    with pytest.raises(ValueError):
        git.git_branch_create("new-feature", revision)


def test_git_switch_does_not_create_remote_tracking_branch(repository):
    run_git_at(repository, "update-ref", "refs/remotes/origin/remote-only", "HEAD")

    with pytest.raises(ValueError, match="does not exist"):
        git.git_switch("remote-only")


def test_git_switch_preserves_conflicting_local_changes(repository):
    # The staged snapshot differs from HEAD; save it on a separate branch.
    run_git_at(repository, "commit", "-m", "Changed on current branch")
    git.git_branch_create("older-version", "HEAD~1")

    with pytest.raises(RuntimeError):
        git.git_switch("older-version")

    assert (repository / "example.txt").read_text() == "working\n"


# --- staging, committing, restoring ----------------------------------------------


def test_git_add_stages_only_selected_literal_paths(repository):
    (repository / "new.txt").write_text("new\n")
    (repository / "other.txt").write_text("leave untracked\n")
    (repository / "*.txt").write_text("literal wildcard\n")
    (repository / "--verbose").write_text("literal option\n")

    assert "Staged paths:" in git.git_add(["new.txt", "*.txt", "--verbose"])

    staged = run_git_at(repository, "diff", "--cached", "--name-only").splitlines()
    assert {"new.txt", "*.txt", "--verbose"} <= set(staged)
    assert "other.txt" not in staged
    # Existing unstaged changes must remain unstaged.
    assert "+working" in git.git_diff()


def test_git_add_without_paths_stages_everything(repository):
    (repository / "new.txt").write_text("new\n")
    (repository / "other.txt").write_text("other\n")

    git.git_add()

    staged = run_git_at(repository, "diff", "--cached", "--name-only").splitlines()
    assert {"new.txt", "other.txt"} <= set(staged)
    assert git.git_diff() == "No differences found."


def test_git_add_stages_deletion(repository):
    (repository / "example.txt").unlink()

    git.git_add(["example.txt"])

    assert "deleted file" in git.git_diff(staged=True)


@pytest.mark.parametrize(
    ("paths", "message"),
    [
        ([], "at least one"),
        ([""], "non-empty"),
        (["   "], "non-empty"),
        (["bad\0name"], "null byte"),
        (["../outside"], "outside the workspace"),
        (["/tmp/outside"], "non-empty|outside"),
        ([".git/config"], r"\.git"),
        (["sub/../.git/config"], r"\.git"),
        (["example.txt", "../outside"], "outside the workspace"),
    ],
)
@pytest.mark.parametrize("tool_name", ["git_add", "git_unstage", "git_restore"])
def test_path_tools_reject_invalid_paths(repository, tool_name, paths, message):
    kwargs = {"confirmed": True} if tool_name == "git_restore" else {}

    with pytest.raises(ValueError, match=message):
        getattr(git, tool_name)(paths, **kwargs)

    # A rejected call must not have touched the repository.
    assert (repository / "example.txt").read_text() == "working\n"
    assert "+staged" in git.git_diff(staged=True)


@posix_only
def test_git_add_stages_a_symlink_but_not_paths_through_it(repository, outside):
    (outside / "target.txt").write_text("outside\n")
    (repository / "link").symlink_to(outside, target_is_directory=True)

    git.git_add(["link"])

    assert run_git_at(repository, "ls-files", "-s", "link").startswith("120000")
    with pytest.raises(ValueError, match="outside the workspace"):
        git.git_add(["link/target.txt"])


def test_unstage_and_commit_preserve_working_changes(repository):
    git.git_unstage(["example.txt"])
    assert git.git_diff(staged=True) == "No differences found."
    assert (repository / "example.txt").read_text() == "working\n"

    git.git_add(["example.txt"])
    (repository / "example.txt").write_text("not committed\n")
    git.git_commit("Selected changes")

    assert run_git_at(repository, "show", "HEAD:example.txt") == "working"
    assert (repository / "example.txt").read_text() == "not committed\n"


def test_unstage_on_unborn_branch(workspace):
    run_git_at(workspace, "init")
    (workspace / "new.txt").write_text("keep me\n")
    run_git_at(workspace, "add", "new.txt")

    git.git_unstage(["new.txt"])

    assert run_git_at(workspace, "ls-files") == ""
    assert (workspace / "new.txt").read_text() == "keep me\n"


def test_restore_requires_confirmation_and_preserves_index(repository):
    with pytest.raises(ValueError, match="confirmation"):
        git.git_restore(["example.txt"])
    assert (repository / "example.txt").read_text() == "working\n"

    git.git_restore(["example.txt"], confirmed=True)

    assert (repository / "example.txt").read_text() == "staged\n"
    assert "+staged" in git.git_diff(staged=True)


def test_restore_treats_wildcards_literally(repository):
    with pytest.raises(RuntimeError, match="did not match"):
        git.git_restore(["*.txt"], confirmed=True)

    assert (repository / "example.txt").read_text() == "working\n"


def test_commit_rejects_empty_message(repository):
    with pytest.raises(ValueError, match="non-empty"):
        git.git_commit("  ")


def test_commit_takes_only_a_message():
    # A former "path" argument was silently ignored and has been removed.
    assert list(inspect.signature(git.git_commit).parameters) == ["message"]


def test_commit_reports_the_new_commit(repository):
    assert git.git_commit("Commit staged work").endswith(": Commit staged work")


@posix_only
def test_commands_do_not_run_repository_hooks(repository):
    # post-commit is not skipped by --no-verify, so this checks the hooks setting itself.
    hook = repository / ".git" / "hooks" / "post-commit"
    hook.write_text("#!/bin/sh\ntouch hook-ran\n")
    hook.chmod(0o755)
    marker = repository / "hook-ran"

    # Control: plain Git runs the hook, so the assertion below is meaningful.
    run_git_at(repository, "commit", "--allow-empty", "-m", "Control commit")
    assert marker.exists()
    marker.unlink()

    (repository / "extra.txt").write_text("extra\n")
    git.git_add(["extra.txt"])
    git.git_commit("Commit through the tool")

    assert not marker.exists()


# --- stash, revert, merge, blame ---------------------------------------------------


def test_stash_save_list_apply_keeps_entry(repository):
    (repository / "untracked.txt").write_text("untracked\n")

    git.git_stash_save("Temporary work", include_untracked=True)

    assert "Temporary work" in git.git_stash_list()
    assert (repository / "example.txt").read_text() == "original\n"
    assert not (repository / "untracked.txt").exists()

    git.git_stash_apply()

    assert (repository / "example.txt").read_text() == "working\n"
    assert (repository / "untracked.txt").read_text() == "untracked\n"
    assert "Temporary work" in git.git_stash_list()


@pytest.mark.parametrize("stash", ["", "--index", "HEAD", "stash@{0};echo hello"])
def test_stash_apply_rejects_non_stash_references(repository, stash):
    with pytest.raises(ValueError):
        git.git_stash_apply(stash)


def test_stash_apply_conflict_keeps_stash_and_conflict_state(repository):
    git.git_stash_save("Conflicting stash")
    (repository / "example.txt").write_text("different base\n")
    git.git_add(["example.txt"])
    git.git_commit("Different base")

    with pytest.raises(RuntimeError):
        git.git_stash_apply()

    assert "Conflicting stash" in git.git_stash_list()
    assert "example.txt" in git.git_conflicts()


def test_revert_creates_commit_and_restores_contents(repository):
    git.git_add(["example.txt"])
    git.git_commit("Change contents")
    changed = run_git_at(repository, "rev-parse", "HEAD")

    git.git_revert(changed)

    assert (repository / "example.txt").read_text() == "original\n"
    assert run_git_at(repository, "rev-parse", "HEAD") != changed
    assert git.git_conflicts() == "No unresolved conflicts."


def test_revert_refuses_merge_commits(repository):
    run_git_at(repository, "reset", "--hard", "HEAD")
    run_git_at(repository, "switch", "-c", "side")
    (repository / "side.txt").write_text("side\n")
    run_git_at(repository, "add", "side.txt")
    run_git_at(repository, "commit", "-m", "Side work")
    run_git_at(repository, "switch", "main")
    (repository / "main.txt").write_text("main\n")
    run_git_at(repository, "add", "main.txt")
    run_git_at(repository, "commit", "-m", "Main work")
    run_git_at(repository, "merge", "--no-ff", "side", "-m", "Merge side")
    head = run_git_at(repository, "rev-parse", "HEAD")

    with pytest.raises(ValueError, match="mainline"):
        git.git_revert("HEAD")

    assert run_git_at(repository, "rev-parse", "HEAD") == head


def test_merge_fast_forwards_successfully(repository):
    original = run_git_at(repository, "branch", "--show-current")
    git.git_add(["example.txt"])
    git.git_commit("Save existing work")
    git.git_branch_create("feature-success")
    git.git_switch("feature-success")
    (repository / "feature.txt").write_text("feature\n")
    git.git_add(["feature.txt"])
    git.git_commit("Add feature")
    target = run_git_at(repository, "rev-parse", "HEAD")
    git.git_switch(original)

    git.git_merge("feature-success")

    assert run_git_at(repository, "rev-parse", "HEAD") == target
    assert (repository / "feature.txt").read_text() == "feature\n"


def test_merge_reports_conflicts_without_discarding_them(repository):
    original = run_git_at(repository, "branch", "--show-current")
    git.git_add(["example.txt"])
    git.git_commit("Main change")
    git.git_branch_create("conflicting", "HEAD~1")
    git.git_switch("conflicting")
    (repository / "example.txt").write_text("other change\n")
    git.git_add(["example.txt"])
    git.git_commit("Conflicting change")
    git.git_switch(original)

    with pytest.raises(RuntimeError):
        git.git_merge("conflicting")

    assert "example.txt" in git.git_conflicts()
    assert "Unresolved conflict: example.txt" in git.git_status()
    assert "<<<<<<<" in (repository / "example.txt").read_text()


def test_conflicts_reports_clean_repository(repository):
    assert git.git_conflicts() == "No unresolved conflicts."


def test_blame_reads_committed_contents_and_range(repository):
    output = git.git_blame("example.txt", start_line=1, end_line=1)

    assert "Test User" in output
    assert "original" in output
    assert "working" not in output
    assert "original" in git.git_blame("example.txt")


@pytest.mark.parametrize(("start", "end"), [(0, 0), (1, -1), (2, 1)])
def test_blame_rejects_invalid_ranges(repository, start, end):
    with pytest.raises(ValueError):
        git.git_blame("example.txt", start_line=start, end_line=end)


@pytest.mark.parametrize("path", ["../outside.txt", ".git/config", ""])
def test_blame_rejects_unsafe_paths(repository, path):
    with pytest.raises(ValueError):
        git.git_blame(path)


# --- remotes -----------------------------------------------------------------------


def test_fetch_pull_and_push_with_local_bare_remote(repository, tmp_path_factory):
    # All remote operations remain on disk; no network or real remote is used.
    bare = tmp_path_factory.mktemp("remote") / "remote.git"
    run_git_at(repository, "init", "--bare", str(bare))
    run_git_at(repository, "remote", "add", "origin", str(bare))
    original = run_git_at(repository, "branch", "--show-current")

    git.git_push(original, set_upstream=True)

    assert (
        run_git_at(repository, "rev-parse", "--abbrev-ref", "@{upstream}")
        == f"origin/{original}"
    )
    assert "origin" in git.git_remote_list()
    git.git_fetch()

    clone = tmp_path_factory.mktemp("clone") / "clone"
    run_git_at(repository, "clone", "--branch", original, str(bare), str(clone))
    run_git_at(clone, "config", "user.name", "Test User")
    run_git_at(clone, "config", "user.email", "test@example.invalid")
    (clone / "remote.txt").write_text("remote update\n")
    run_git_at(clone, "add", "remote.txt")
    run_git_at(clone, "commit", "-m", "Remote update")
    run_git_at(clone, "push", "origin", original)

    git.git_pull("origin", original)

    assert (repository / "remote.txt").read_text() == "remote update\n"
    assert (repository / "example.txt").read_text() == "working\n"


def test_pull_and_push_refuse_diverged_history(repository, tmp_path_factory):
    bare = tmp_path_factory.mktemp("diverged") / "diverged.git"
    run_git_at(repository, "init", "--bare", str(bare))
    run_git_at(repository, "remote", "add", "origin", str(bare))
    branch = run_git_at(repository, "branch", "--show-current")
    git.git_push(branch)
    clone = tmp_path_factory.mktemp("diverged-clone") / "clone"
    run_git_at(repository, "clone", "--branch", branch, str(bare), str(clone))
    run_git_at(clone, "config", "user.name", "Test User")
    run_git_at(clone, "config", "user.email", "test@example.invalid")
    run_git_at(clone, "commit", "--allow-empty", "-m", "Remote divergence")
    run_git_at(clone, "push", "origin", branch)
    git.git_add(["example.txt"])
    git.git_commit("Local divergence")
    local_head = run_git_at(repository, "rev-parse", "HEAD")

    with pytest.raises(RuntimeError):
        git.git_pull("origin", branch)
    assert run_git_at(repository, "rev-parse", "HEAD") == local_head

    # A normal push must not overwrite the remote's newer history either.
    with pytest.raises(RuntimeError):
        git.git_push(branch)
    assert run_git_at(bare, "rev-parse", f"refs/heads/{branch}") != local_head


@pytest.mark.parametrize(
    "remote", ["", "--all", "https://example.invalid/repo.git", "missing"]
)
def test_network_tools_require_configured_remotes(repository, remote):
    for operation in (
        lambda: git.git_fetch(remote),
        lambda: git.git_pull(remote, "main"),
        lambda: git.git_push("main", remote),
    ):
        with pytest.raises(ValueError):
            operation()


# --- the shared runner ---------------------------------------------------------------


def test_shared_runner_translates_timeout(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("git", 15)

    monkeypatch.setattr(git.subprocess, "run", timeout)

    with pytest.raises(TimeoutError, match="Git status timed out"):
        git.git_status()


def test_runner_names_the_subcommand_even_after_config_options(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("git", 15)

    monkeypatch.setattr(git.subprocess, "run", timeout)

    with pytest.raises(TimeoutError, match="Git push timed out"):
        git._run_git(["-c", "remote.origin.mirror=false", "push"])


def test_runner_raises_the_requested_error_type_with_git_output(repository):
    with pytest.raises(ValueError, match="fatal"):
        git._run_git(["rev-parse", "--verify", "no-such-ref"], error_type=ValueError)

    with pytest.raises(RuntimeError, match="fatal"):
        git._run_git(["rev-parse", "--verify", "no-such-ref"])


@pytest.mark.parametrize("target", ["..", ".git", "OUTSIDE", "LINK"])
def test_runner_rejects_directories_outside_the_workspace(repository, outside, target):
    if target == "LINK":
        if os.name == "nt":
            pytest.skip("needs symlinks")
        (repository / "link").symlink_to(outside, target_is_directory=True)
        target = "link"
    elif target == "OUTSIDE":
        target = str(outside)

    with pytest.raises(ValueError):
        git._run_git(["status"], path=target)


def test_runner_runs_in_a_workspace_subdirectory(repository):
    (repository / "sub").mkdir()

    assert git._run_git(["rev-parse", "--show-prefix"], path="sub") == "sub/"


# --- status and registration -------------------------------------------------------


def test_git_tools_loaded_once_with_shared_registry():
    from ipsolver.l2_tools.implementations import registry

    names = [name for name in vars(git) if name.startswith("git_")]
    names.append("initialize_repository")

    for name in names:
        assert registry.get(name) is getattr(git, name)
        schemas = [
            schema
            for schema in registry.get_schemas()
            if schema["function"]["name"] == name
        ]
        assert len(schemas) == 1


def test_status_explains_initialized_repository_without_commits(workspace):
    git.git_init()
    (workspace / "init.txt").write_text("example\n")

    output = git.git_status()

    assert "Git repository detected." in output
    assert "git_init is not needed" in output
    assert "Current branch: main." in output
    assert "No commits have been created yet." in output
    assert "Untracked file: init.txt" in output
    assert "# branch.oid (initial)" in output
    assert "Raw Git status" in output
    assert "Working tree is clean" not in output


def test_status_explains_staged_and_unstaged_changes(repository):
    output = git.git_status()

    assert "Current commit:" in output
    assert "Staged change (M): example.txt" in output
    assert "Unstaged change (M): example.txt" in output
    assert "No commits have been created" not in output


def test_status_reports_clean_detached_repository(repository):
    run_git_at(repository, "reset", "--hard", "HEAD")
    run_git_at(repository, "switch", "--detach", "HEAD")

    output = git.git_status()

    assert "Detached HEAD" in output
    assert "Working tree is clean" in output


def test_status_reports_missing_repository_as_error(workspace):
    with pytest.raises(RuntimeError, match="not a git repository"):
        git.git_status()


def test_status_explains_staged_rename(repository):
    run_git_at(repository, "reset", "--hard", "HEAD")
    run_git_at(repository, "mv", "example.txt", "renamed.txt")

    assert "Staged change (R): example.txt -> renamed.txt" in git.git_status()
