import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

IDENTITY_VARIABLES = {
    "GIT_AUTHOR_NAME": "Dotenv Author",
    "GIT_AUTHOR_EMAIL": "author@example.invalid",
    "GIT_COMMITTER_NAME": "Dotenv Committer",
    "GIT_COMMITTER_EMAIL": "committer@example.invalid",
}

EXPECTED_MODE = {
    None: None,
    "local": "local",
    "ollama": "local",
    "cloud": "cloud",
    "openrouter": "cloud",
}


@pytest.mark.parametrize("mode", [None, "local", "ollama", "cloud", "openrouter"])
@pytest.mark.parametrize("override", [True, False])
def test_runner_passes_user_identity_without_changing_git_config(
    tmp_path, override, mode
):
    runner = Path(__file__).resolve().parents[1] / "runner.sh"
    shutil.copyfile(runner, tmp_path / "runner.sh")
    executables = tmp_path / "bin"
    executables.mkdir()
    docker = executables / "docker"
    docker.write_text(
        f"#!{Path(sys.executable).resolve()}\n"
        "import json, os, sys\n"
        "if 'run' in sys.argv:\n"
        "    passed_mode = os.environ.get('MODE')\n"
        "    for i, arg in enumerate(sys.argv):\n"
        "        if arg == '-e' and i + 1 < len(sys.argv) and sys.argv[i + 1].startswith('MODE='):\n"
        "            passed_mode = sys.argv[i + 1].split('=', 1)[1]\n"
        f"    identity = {{key: os.environ.get(key) for key in {IDENTITY_VARIABLES!r}}}\n"
        "    print(json.dumps({'identity': identity, 'mode': passed_mode}))\n"
    )
    docker.chmod(0o755)
    git = executables / "git"
    git.write_text(
        f"#!{Path(sys.executable).resolve()}\n"
        "import sys\n"
        # Unexpected config writes must fail this test.
        "assert len(sys.argv) == 3 and sys.argv[1] == 'config'\n"
        "assert sys.argv[2] in ('user.name', 'user.email')\n"
        # Host git config must never be a source of identity.
        "sys.exit(1)\n"
    )
    git.chmod(0o755)

    env = os.environ.copy()
    for variable in (*IDENTITY_VARIABLES, "MODE"):
        env.pop(variable, None)
    env["PATH"] = str(executables) + os.pathsep + env["PATH"]
    if override:
        env.update(
            GIT_AUTHOR_NAME="Explicit Author",
            GIT_AUTHOR_EMAIL="author@example.invalid",
            GIT_COMMITTER_NAME="Explicit Committer",
            GIT_COMMITTER_EMAIL="committer@example.invalid",
        )
    if IDENTITY_VARIABLES:
        (tmp_path / ".env").write_text(
            "".join(f"{k}={v}\n" for k, v in IDENTITY_VARIABLES.items())
        )

    result = subprocess.run(
        ["bash", str(tmp_path / "runner.sh"), *(["run", mode] if mode else [])],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(result.stdout)
    assert payload["mode"] == EXPECTED_MODE[mode]
    identity = payload["identity"]

    if override:
        assert identity == {key: env[key] for key in IDENTITY_VARIABLES}
    else:
        assert all(value is None for value in identity.values())


def test_compose_identity_is_used_by_git_tools(tmp_path, monkeypatch):
    from ipsolver.l2_tools.implementations import git

    monkeypatch.setattr(git, "WORKSPACE_PATH", str(tmp_path))
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Current User")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "current@example.invalid")
    for variable in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(variable, raising=False)

    git.git_init()
    (tmp_path / "example.txt").write_text("example\n")
    git.git_add(["example.txt"])
    git.git_commit("Use current user")

    result = subprocess.run(
        ["git", "log", "-1", "--format=%an|%ae|%cn|%ce"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == (
        "Current User|current@example.invalid|Current User|current@example.invalid"
    )
