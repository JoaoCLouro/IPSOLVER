import subprocess
from pathlib import Path

import pytest

from ipsolver.l2_tools.implementations import git


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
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
