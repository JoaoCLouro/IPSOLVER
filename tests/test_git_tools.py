import subprocess
from pathlib import Path

import pytest

from ipsolver.l2_tools.implementations import git


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Hooks may export repository-specific Git settings; keep tests isolated.
    for variable in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ):
        monkeypatch.delenv(variable, raising=False)
    # Git identity environment variables override repository-local configuration.
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test User")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.invalid")

    def run(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    run("init")
    run("config", "user.name", "Test User")
    run("config", "user.email", "test@example.invalid")
    (tmp_path / "example.txt").write_text("original\n")
    run("add", "example.txt")
    run("commit", "-m", "Initial")
    (tmp_path / "example.txt").write_text("staged\n")
    run("add", "example.txt")
    (tmp_path / "example.txt").write_text("working\n")
    monkeypatch.setattr(git, "WORKSPACE_PATH", str(tmp_path))
    return tmp_path


def test_git_init_creates_repository_with_main_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(git, "WORKSPACE_PATH", str(tmp_path))

    result = git.git_init()

    assert result
    assert (tmp_path / ".git").is_dir()
    assert run_git_at(tmp_path, "rev-parse", "--is-inside-work-tree") == "true"
    assert run_git_at(tmp_path, "symbolic-ref", "--short", "HEAD") == "main"
    assert run_git_at(tmp_path, "ls-files") == ""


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
    "arguments", [{"head": "HEAD"}, {"staged": True, "base": "HEAD", "head": "HEAD"}]
)
def test_git_diff_rejects_conflicting_arguments(arguments):
    with pytest.raises(ValueError):
        git.git_diff(**arguments)


def test_git_log_limits_history_and_includes_commit_details(repository):
    subprocess.run(
        ["git", "commit", "--allow-empty", "-m", "Second commit"],
        cwd=repository,
        check=True,
        capture_output=True,
    )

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


def test_git_branch_list_marks_current_and_controls_remote_visibility(repository):
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repository, check=True, capture_output=True, text=True
        ).stdout.strip()

    current = run("branch", "--show-current")
    run("branch", "feature-example")
    run("update-ref", "refs/remotes/origin/remote-example", "HEAD")
    run("config", "color.branch", "always")

    local = git.git_branch_list()
    assert f"* {current}" in local
    assert "feature-example" in local
    assert "remote-example" not in local
    assert "\x1b[" not in local

    all_branches = git.git_branch_list(include_remote=True)
    assert "remotes/origin/remote-example" in all_branches
    assert f"* {current}" in all_branches
    assert "\x1b[" not in all_branches


def test_git_branch_create_does_not_switch_and_refuses_existing(repository):
    def current() -> str:
        return subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    original = current()
    assert "Created branch 'new-feature'" in git.git_branch_create("new-feature")
    assert current() == original
    with pytest.raises(RuntimeError):
        git.git_branch_create("new-feature")
    assert "Active branch is 'new-feature'" in git.git_switch("new-feature")
    assert current() == "new-feature"
    assert (repository / "example.txt").read_text() == "working\n"


@pytest.mark.parametrize("name", ["", "--force", "bad name", "@{-1}"])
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
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/remote-only", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
    )
    with pytest.raises(ValueError, match="does not exist"):
        git.git_switch("remote-only")


def test_git_switch_preserves_conflicting_local_changes(repository):
    # The staged snapshot differs from HEAD; save it on a separate branch.
    subprocess.run(
        ["git", "commit", "-m", "Changed on current branch"],
        cwd=repository,
        check=True,
        capture_output=True,
    )
    git.git_branch_create("older-version", "HEAD~1")

    with pytest.raises(RuntimeError):
        git.git_switch("older-version")

    assert (repository / "example.txt").read_text() == "working\n"


def test_git_add_stages_only_selected_literal_paths(repository):
    (repository / "new.txt").write_text("new\n")
    (repository / "other.txt").write_text("leave untracked\n")
    (repository / "*.txt").write_text("literal wildcard\n")
    (repository / "--verbose").write_text("literal option\n")

    result = git.git_add(["new.txt", "*.txt", "--verbose"])

    assert "Staged paths:" in result
    staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert "new.txt" in staged
    assert "*.txt" in staged
    assert "--verbose" in staged
    assert "other.txt" not in staged
    # Existing unstaged changes must remain unstaged.
    assert "+working" in git.git_diff()


@pytest.mark.parametrize("paths", [[], [""], ["/tmp/outside"], ["../outside"]])
def test_git_add_rejects_invalid_paths(repository, paths):
    with pytest.raises(ValueError):
        git.git_add(paths)


def test_git_add_stages_deletion(repository):
    (repository / "example.txt").unlink()
    git.git_add(["example.txt"])
    assert "deleted file" in git.git_diff(staged=True)


def run_git_at(path: Path, *args: str) -> str:
    """Run setup and verification commands against a temporary repository."""
    return subprocess.run(
        ["git", *args], cwd=path, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_unstage_and_commit_preserve_working_changes(repository):
    git.git_unstage(["example.txt"])
    assert git.git_diff(staged=True) == "No differences found."
    assert (repository / "example.txt").read_text() == "working\n"
    git.git_add(["example.txt"])
    (repository / "example.txt").write_text("not committed\n")
    git.git_commit("Selected changes")
    assert run_git_at(repository, "show", "HEAD:example.txt") == "working"
    assert (repository / "example.txt").read_text() == "not committed\n"


def test_unstage_on_unborn_branch(tmp_path, monkeypatch):
    run_git_at(tmp_path, "init")
    (tmp_path / "new.txt").write_text("keep me\n")
    run_git_at(tmp_path, "add", "new.txt")
    monkeypatch.setattr(git, "WORKSPACE_PATH", str(tmp_path))
    git.git_unstage(["new.txt"])
    assert run_git_at(tmp_path, "ls-files") == ""
    assert (tmp_path / "new.txt").read_text() == "keep me\n"


def test_restore_requires_confirmation_and_preserves_index(repository):
    with pytest.raises(ValueError, match="confirmation"):
        git.git_restore(["example.txt"])
    assert (repository / "example.txt").read_text() == "working\n"
    git.git_restore(["example.txt"], confirmed=True)
    assert (repository / "example.txt").read_text() == "staged\n"
    assert "+staged" in git.git_diff(staged=True)


@pytest.mark.parametrize("tool", [git.git_unstage, git.git_restore])
@pytest.mark.parametrize("paths", [[], [""], ["../outside"], ["/tmp/outside"]])
def test_new_path_tools_reject_invalid_paths(repository, tool, paths):
    kwargs = {"confirmed": True} if tool is git.git_restore else {}
    with pytest.raises(ValueError):
        tool(paths, **kwargs)


def test_commit_rejects_empty_message(repository):
    with pytest.raises(ValueError):
        git.git_commit("  ")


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


def test_revert_creates_commit_and_restores_contents(repository):
    git.git_add(["example.txt"])
    git.git_commit("Change contents")
    changed = run_git_at(repository, "rev-parse", "HEAD")
    git.git_revert(changed)
    assert (repository / "example.txt").read_text() == "original\n"
    assert run_git_at(repository, "rev-parse", "HEAD") != changed
    assert git.git_conflicts() == "No unresolved conflicts."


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
    assert "<<<<<<<" in (repository / "example.txt").read_text()


def test_blame_reads_committed_contents_and_range(repository):
    output = git.git_blame("example.txt", start_line=1, end_line=1)
    assert "Test User" in output
    assert "original" in output
    assert "working" not in output
    assert "original" in git.git_blame("example.txt")


@pytest.mark.parametrize("start,end", [(0, 0), (1, -1), (2, 1)])
def test_blame_rejects_invalid_ranges(repository, start, end):
    with pytest.raises(ValueError):
        git.git_blame("example.txt", start_line=start, end_line=end)


def test_fetch_pull_and_push_with_local_bare_remote(repository, tmp_path):
    # All remote operations remain on disk; no network or real remote is used.
    bare = tmp_path / "remote.git"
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

    clone = tmp_path / "clone"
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


def test_pull_refuses_diverged_history(repository, tmp_path):
    bare = tmp_path / "diverged.git"
    run_git_at(repository, "init", "--bare", str(bare))
    run_git_at(repository, "remote", "add", "origin", str(bare))
    branch = run_git_at(repository, "branch", "--show-current")
    git.git_push(branch)
    clone = tmp_path / "diverged-clone"
    run_git_at(repository, "clone", "--branch", branch, str(bare), str(clone))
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


def test_stash_apply_conflict_keeps_stash_and_conflict_state(repository):
    git.git_stash_save("Conflicting stash")
    (repository / "example.txt").write_text("different base\n")
    git.git_add(["example.txt"])
    git.git_commit("Different base")
    with pytest.raises(RuntimeError):
        git.git_stash_apply()
    assert "Conflicting stash" in git.git_stash_list()
    assert "example.txt" in git.git_conflicts()


def test_shared_runner_translates_timeout(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("git", 15)

    monkeypatch.setattr(git.subprocess, "run", timeout)
    with pytest.raises(TimeoutError, match="timed out"):
        git.git_status()


def test_git_tools_loaded_once_with_shared_registry():
    from ipsolver.l2_tools.implementations import registry

    for name in (name for name in vars(git) if name.startswith("git_")):
        assert registry.get(name) is getattr(git, name)
        schemas = [
            schema
            for schema in registry.get_schemas()
            if schema["function"]["name"] == name
        ]
        assert len(schemas) == 1


def test_status_explains_initialized_repository_without_commits(tmp_path, monkeypatch):
    monkeypatch.setattr(git, "WORKSPACE_PATH", str(tmp_path))
    git.git_init()
    (tmp_path / "init.txt").write_text("example\n")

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


def test_status_reports_missing_repository_as_error(tmp_path, monkeypatch):
    monkeypatch.setattr(git, "WORKSPACE_PATH", str(tmp_path))

    with pytest.raises(RuntimeError, match="not a git repository"):
        git.git_status()


def test_status_explains_staged_rename(repository):
    run_git_at(repository, "reset", "--hard", "HEAD")
    run_git_at(repository, "mv", "example.txt", "renamed.txt")

    assert "Staged change (R): example.txt -> renamed.txt" in git.git_status()
