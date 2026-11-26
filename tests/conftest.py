"""Shared fixtures for the tool tests."""

import os
from pathlib import Path

import pytest

from ipsolver.l2_tools.implementations import commands, files, git

# Settings a Git hook may export that would point Git away from the test repository.
_REPOSITORY_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)


@pytest.fixture(autouse=True)
def isolated_git_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Make every test independent of the developer's machine and repositories."""
    for variable in _REPOSITORY_VARIABLES:
        monkeypatch.delenv(variable, raising=False)

    # Ignore personal and system Git configuration (signing, hooks, default branch...).
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    # Never discover a repository that happens to contain the temporary directory.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path_factory.getbasetemp()))

    # Identity environment variables override repository-local configuration.
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test User")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.invalid")


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty temporary directory used as the workspace by every tool module."""
    for module in (commands, files, git):
        monkeypatch.setattr(module, "WORKSPACE_PATH", str(tmp_path))
    return tmp_path


@pytest.fixture
def outside(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A directory that is deliberately outside the workspace."""
    return tmp_path_factory.mktemp("outside")
