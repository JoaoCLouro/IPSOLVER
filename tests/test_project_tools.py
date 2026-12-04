import errno
import json
import os
import shutil
import subprocess
import tomllib
import xml.etree.ElementTree as ET
from http import HTTPStatus
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
import yaml

from ipsolver.l1_connection_shell.sandbox import dispatch
from ipsolver.l2_tools.implementations import project, registry, setup_project

HOOKS = Path(".pre-commit-config.yaml")
WORKFLOW = Path(".github/workflows/ci.yml")


def test_java_template_creates_a_maven_project_in_the_requested_directory(workspace):
    setup_project(
        language=" Java ", name="my-app", path="apps/demo", component="template"
    )

    root = workspace / "apps/demo"
    pom = ET.parse(root / "pom.xml")
    assert pom.findtext("{*}artifactId") == "my-app"
    assert "junit-jupiter" in [
        dep.findtext("{*}artifactId")
        for dep in pom.findall(".//{*}dependency")
        if dep.findtext("{*}scope") == "test"
    ]
    assert (root / "src/main/java/com/example/App.java").is_file()
    assert (root / "src/test/java/com/example/AppTest.java").is_file()
    assert not (root / HOOKS).exists()
    assert not (root / WORKFLOW).exists()
    assert not (workspace / "pom.xml").exists()


def test_python_template_keeps_the_distribution_name_and_creates_an_importable_package(
    workspace,
):
    setup_project(language="python", name="my-app", component="template")

    manifest = tomllib.loads((workspace / "pyproject.toml").read_text())
    assert manifest["project"]["name"] == "my-app"
    package = workspace / "src/my_app/__init__.py"
    assert "my-app" in package.read_text()
    sample = workspace / "tests/test_my_app.py"
    assert sample.is_file()
    assert "my-app" in sample.read_text()


@pytest.mark.parametrize(
    ("language", "arguments", "directory"),
    [
        ("JavaScript", {}, "."),
        ("js", {"path": "apps/web"}, "apps/web"),
        ("Node.js", {"path": "src"}, "src"),
    ],
)
def test_javascript_setup_places_the_manifest_at_the_requested_root(
    workspace, language, arguments, directory
):
    status, message = dispatch(
        registry, "setup_project", {"language": language, **arguments}
    )
    assert status == HTTPStatus.OK, message

    root = workspace / directory
    manifest = json.loads((root / "package.json").read_text())
    assert manifest["name"] == "app"
    assert manifest["main"] == "src/index.js"
    assert (root / manifest["main"]).is_file()
    sample = root / "test/index.test.js"
    assert "Hello from app!" in sample.read_text()
    assert (root / HOOKS).is_file()
    assert (root / WORKFLOW).is_file()
    assert list(workspace.rglob("package.json")) == [root / "package.json"]


def test_starter_copies_plain_filenames_and_ignores_python_bytecode(
    workspace, monkeypatch
):
    templates = workspace / "templates"
    source = templates / "python" / "docs"
    source.mkdir(parents=True)
    (source / "LICENSE").write_text("License for __PROJECT_NAME__\n")
    (source / ".editorconfig").write_text("root = true\n")
    (source / "__pycache__").mkdir()
    (source / "__pycache__" / "CACHEDIR.TAG").write_text("cache metadata\n")
    (source / "legacy.pyc").write_bytes(b"\xff")
    monkeypatch.setattr(project, "_TEMPLATES", templates)

    setup_project(language="python", name="my-app", path="demo", component="template")

    docs = workspace / "demo/docs"
    assert {path.name for path in docs.iterdir()} == {"LICENSE", ".editorconfig"}
    assert (docs / "LICENSE").read_text() == "License for my-app\n"
    assert (docs / ".editorconfig").read_text() == "root = true\n"


@pytest.mark.parametrize(
    ("language", "manifest", "command"),
    [
        ("java", "pom.xml", "mvn --batch-mode verify"),
        ("python", "pyproject.toml", "python -m unittest discover"),
        ("javascript", "package.json", "npm run test"),
    ],
)
def test_default_setup_combines_the_template_hooks_and_language_ci(
    workspace, language, manifest, command
):
    setup_project(language=language)

    assert (workspace / manifest).is_file()
    assert (workspace / ".gitignore").is_file()
    assert (workspace / HOOKS).is_file()
    # BaseLoader keeps the GitHub Actions key "on" as a string.
    workflow = yaml.load((workspace / WORKFLOW).read_text(), Loader=yaml.BaseLoader)
    assert {"push", "pull_request"} <= set(workflow["on"])
    commands = [
        step["run"]
        for job in workflow["jobs"].values()
        for step in job["steps"]
        if "run" in step
    ]
    assert any("pre-commit run --all-files" in run for run in commands)
    assert any(command in run for run in commands)


def test_pre_commit_alone_works_without_a_language_through_the_sandbox(workspace):
    status, message = dispatch(registry, "setup_project", {"component": "pre-commit"})

    assert status == HTTPStatus.OK, message
    assert list(workspace.iterdir()) == [workspace / HOOKS]
    config = yaml.safe_load((workspace / HOOKS).read_text())
    hooks = {hook["id"] for repo in config["repos"] for hook in repo["hooks"]}
    assert {
        "trailing-whitespace",
        "end-of-file-fixer",
        "detect-private-key",
        "check-merge-conflict",
        "check-yaml",
        "check-added-large-files",
    } <= hooks


def test_ci_alone_creates_only_the_workflow_and_its_hook_config(workspace):
    setup_project(language="python", component="ci")

    assert {p.relative_to(workspace) for p in workspace.rglob("*") if p.is_file()} == {
        WORKFLOW,
        HOOKS,
    }


def test_rerun_restores_missing_files_and_keeps_user_edits(workspace):
    setup_project(language="python")
    (workspace / HOOKS).write_text("# Custom hooks\nrepos: []\n")
    (workspace / WORKFLOW).unlink()

    result = setup_project(language="python")

    assert (workspace / HOOKS).read_text() == "# Custom hooks\nrepos: []\n"
    assert (workspace / WORKFLOW).is_file()
    assert f"Created: {WORKFLOW.as_posix()}" in result
    assert "Created: none" in setup_project(language="python")


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"language": "go"}, "Choose a project language"),
        ({"component": "ci"}, "Choose a project language"),
        ({"component": "deploy"}, "Choose a component"),
        ({"language": "java", "name": "../bad"}, "project name"),
        ({"language": "python", "name": "class"}, "Python keyword"),
    ],
)
def test_invalid_arguments_report_an_error_without_creating_files(
    workspace, arguments, error
):
    status, message = dispatch(registry, "setup_project", arguments)

    assert status == HTTPStatus.UNPROCESSABLE_ENTITY
    assert error in message
    assert not list(workspace.iterdir())


@pytest.mark.parametrize("path", ["..", ".git/hooks"])
def test_project_root_must_be_in_the_workspace_and_outside_git(workspace, path):
    with pytest.raises(PermissionError, match="Access denied"):
        setup_project(language="java", path=path)
    assert not list(workspace.iterdir())


@pytest.mark.skipif(os.name == "nt", reason="requires directory symlinks")
def test_symlinked_workflow_directory_cannot_redirect_setup_writes(workspace, outside):
    link = workspace / ".github"
    link.symlink_to(outside, target_is_directory=True)

    with pytest.raises(PermissionError, match="outside the workspace"):
        setup_project(language="java")

    assert list(workspace.iterdir()) == [link]
    assert not list(outside.iterdir())


@pytest.mark.skipif(os.name == "nt", reason="requires file symlinks")
def test_hook_config_cannot_redirect_to_another_workspace_file(workspace):
    target = workspace / "other.yaml"
    (workspace / HOOKS).symlink_to(target)

    with pytest.raises(ValueError, match="symbolic link"):
        setup_project(component="pre-commit")

    assert not target.exists()
    assert (workspace / HOOKS).is_symlink()


def test_setup_preserves_a_directory_at_the_manifest_path(workspace):
    manifest = workspace / "pom.xml"
    manifest.mkdir()

    with pytest.raises(ValueError, match="regular file"):
        setup_project(language="java")

    assert list(workspace.iterdir()) == [manifest]
    assert manifest.is_dir()


def test_conflicting_layout_is_reported_before_creating_any_files(workspace):
    blocker = workspace / "src"
    blocker.write_text("existing file")

    with pytest.raises(NotADirectoryError):
        setup_project(language="java")

    assert list(workspace.iterdir()) == [blocker]
    assert blocker.read_text() == "existing file"


def test_failed_write_is_cleaned_up_so_setup_can_retry(workspace, monkeypatch):
    config = workspace / HOOKS
    original_open = Path.open

    def open_with_write_failure(path, mode="r", *args, **kwargs):
        handle = original_open(path, mode, *args, **kwargs)
        if path == config and mode in {"x", "xb"}:
            handle.write(b"partial")
            handle.write = Mock(side_effect=OSError("disk full"))
        return handle

    with monkeypatch.context() as patch_ctx:
        patch_ctx.setattr(Path, "open", open_with_write_failure)
        with pytest.raises(OSError, match="disk full"):
            setup_project(component="pre-commit")

    assert not config.exists()
    setup_project(component="pre-commit")
    assert yaml.safe_load(config.read_text())["repos"]


@pytest.mark.parametrize(
    ("language", "destination"),
    [
        ("python", "tests/test_shopping_cart.py"),
        ("js", "test/shopping_cart.test.js"),
        ("java", "src/test/java/com/example/ShoppingCartTest.java"),
    ],
)
def test_write_project_test_uses_discoverable_names_and_preserves_edits(
    workspace, language, destination
):
    args = {
        "language": language,
        "name": "shopping_cart",
        "path": "store",
        "content": "first\n",
    }
    status, result = dispatch(registry, "write_project_test", args)
    assert status == HTTPStatus.OK, result
    status, result = dispatch(
        registry, "write_project_test", {**args, "content": "second\n"}
    )
    assert status == HTTPStatus.OK, result
    assert "Kept existing" in result
    assert (workspace / "store" / destination).read_text() == "first\n"


def test_write_project_test_overwrites_existing_test_when_requested(workspace):
    args = {
        "language": "python",
        "name": "calculator",
        "content": "first\n",
    }
    dispatch(registry, "write_project_test", args)

    status, result = dispatch(
        registry,
        "write_project_test",
        {**args, "content": "second\n", "overwrite": True},
    )
    assert status == HTTPStatus.OK, result
    assert "Updated: tests/test_calculator.py" in result
    assert (workspace / "tests/test_calculator.py").read_text() == "second\n"


def test_write_project_test_rejects_paths_in_test_name(workspace):
    status, _ = dispatch(
        registry,
        "write_project_test",
        {"language": "python", "name": "../escape", "content": "pass"},
    )
    assert status == HTTPStatus.UNPROCESSABLE_ENTITY
    assert not list(workspace.iterdir())


def test_open_oserror_does_not_delete_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OSError during Path.open (e.g. EMFILE) must not unlink an existing file."""
    monkeypatch.chdir(tmp_path)
    existing_file = tmp_path / "pyproject.toml"
    original_content = "[project]\nname = 'keep-me'\n"
    existing_file.write_text(original_content, encoding="utf-8")

    real_open = Path.open

    def fail_on_target_open(self: Path, *args, **kwargs):
        if self.resolve() == existing_file.resolve():
            raise OSError(errno.EMFILE, "Too many open files", str(self))
        return real_open(self, *args, **kwargs)

    with (
        patch.object(Path, "open", fail_on_target_open),
        pytest.raises(OSError),
    ):
        setup_project("python")

    assert existing_file.exists()
    assert existing_file.read_text(encoding="utf-8") == original_content


def test_write_oserror_unlinks_newly_created_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OSError during write() after exclusive open succeeds must clean up the file."""
    monkeypatch.chdir(tmp_path)
    target_file = tmp_path / "pyproject.toml"
    real_open = Path.open

    def fail_on_write(self: Path, *args, **kwargs):
        if self.resolve() == target_file.resolve():
            target_file.touch()
            mock_handle = MagicMock()
            mock_handle.__enter__.return_value = mock_handle
            mock_handle.write.side_effect = OSError(
                errno.ENOSPC, "No space left on device"
            )
            return mock_handle
        return real_open(self, *args, **kwargs)

    with (
        patch.object(Path, "open", fail_on_write),
        pytest.raises(OSError),
    ):
        setup_project("python")

    assert not target_file.exists()


# ------------------------------------------------------------------
# run_test coverage
# ------------------------------------------------------------------


def test_run_test_executes_real_python_unittest_and_reports_pass_and_fail(workspace):
    setup_project(language="python", name="calc", component="template")
    dispatch(
        registry,
        "write_project_test",
        {
            "language": "python",
            "name": "math_ops",
            "content": (
                "import unittest\n\n"
                "class TestMathOps(unittest.TestCase):\n"
                "    def test_add(self):\n"
                "        self.assertEqual(1 + 1, 2)\n"
            ),
        },
    )

    status, output = dispatch(
        registry, "run_test", {"language": "python", "name": "math_ops"}
    )
    assert status == HTTPStatus.OK, output
    assert "Status: PASSED" in output
    assert "Ran 1 test" in output

    (workspace / "tests/test_math_ops.py").unlink()
    shutil.rmtree(workspace / "tests/__pycache__", ignore_errors=True)
    dispatch(
        registry,
        "write_project_test",
        {
            "language": "python",
            "name": "math_ops",
            "content": (
                "import unittest\n\n"
                "class TestMathOps(unittest.TestCase):\n"
                "    def test_add(self):\n"
                "        self.assertEqual(1 + 1, 3)\n"
            ),
        },
    )

    status, output = dispatch(
        registry, "run_test", {"language": "python", "name": "test_math_ops"}
    )
    assert status == HTTPStatus.OK, output
    assert "Status: FAILED (exit 1)" in output
    assert "AssertionError: 2 != 3" in output


@pytest.mark.parametrize(
    ("language", "test_name", "lookup_name", "expected_cmd"),
    [
        (
            "java",
            "shopping_cart",
            "shopping_cart",
            ["mvn", "-B", "test", "-Dtest=com.example.ShoppingCartTest"],
        ),
        (
            "java",
            "shopping_cart",
            "ShoppingCartTest",
            ["mvn", "-B", "test", "-Dtest=com.example.ShoppingCartTest"],
        ),
        (
            "python",
            "calculator",
            "calculator",
            ["python3", "-B", "-m", "unittest", "tests/test_calculator.py"],
        ),
        (
            "python",
            "calculator",
            "test_calculator",
            ["python3", "-B", "-m", "unittest", "tests/test_calculator.py"],
        ),
        (
            "javascript",
            "router",
            "router",
            ["node", "--test", "test/router.test.js"],
        ),
    ],
)
def test_run_test_builds_expected_command_for_each_language(
    workspace, monkeypatch, language, test_name, lookup_name, expected_cmd
):
    dispatch(
        registry,
        "write_project_test",
        {"language": language, "name": test_name, "content": "// test\n"},
    )

    recorded: dict[str, object] = {}

    def fake_run(cmd, *, cwd, capture_output, text, timeout, check):
        recorded["cmd"] = cmd
        recorded["cwd"] = cwd
        return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    status, output = dispatch(
        registry, "run_test", {"language": language, "name": lookup_name}
    )
    assert status == HTTPStatus.OK, output
    assert recorded["cmd"] == expected_cmd
    assert recorded["cwd"] == workspace
    assert "Status: PASSED" in output


@pytest.mark.parametrize(
    ("language", "expected_cmd"),
    [
        ("java", ["mvn", "-B", "test"]),
        ("python", ["python3", "-B", "-m", "unittest", "discover", "-s", "tests"]),
        ("javascript", ["node", "--test"]),
    ],
)
def test_run_test_without_name_runs_full_suite(
    workspace, monkeypatch, language, expected_cmd
):
    def fake_run(cmd, *, cwd, capture_output, text, timeout, check):
        assert cmd == expected_cmd
        assert cwd == workspace
        return subprocess.CompletedProcess(cmd, 0, stdout="All green\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    status, output = dispatch(registry, "run_test", {"language": language})
    assert status == HTTPStatus.OK, output
    assert "Status: PASSED" in output
    assert "All green" in output


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"language": "go"}, "Choose a project language"),
        ({"language": "python", "name": "../escape"}, "test subject"),
        ({"language": "python", "name": "missing_subject"}, "does not exist"),
        ({"language": "python", "path": "nonexistent_dir"}, "does not exist"),
    ],
)
def test_run_test_rejects_invalid_inputs_and_missing_targets(
    workspace, arguments, error
):
    status, message = dispatch(registry, "run_test", arguments)
    assert status == HTTPStatus.UNPROCESSABLE_ENTITY
    assert error in message


def test_run_test_handles_timeout_and_missing_runner(workspace, monkeypatch):
    def raise_timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=60)

    monkeypatch.setattr(subprocess, "run", raise_timeout)
    status, output = dispatch(registry, "run_test", {"language": "python"})
    assert status == HTTPStatus.OK
    assert "FAILED (timed out" in output

    def raise_not_found(cmd, **kwargs):
        raise FileNotFoundError(errno.ENOENT, "No such file", cmd[0])

    monkeypatch.setattr(subprocess, "run", raise_not_found)
    status, message = dispatch(registry, "run_test", {"language": "java"})
    assert status == HTTPStatus.UNPROCESSABLE_ENTITY
    assert "Test runner 'mvn' is not installed" in message


# ------------------------------------------------------------------
# Output condensing
# ------------------------------------------------------------------

MAVEN_COMPILE_FAILURE = """\
[INFO] Recompiling the module because of changed source code.
[ERROR] COMPILATION ERROR :
[ERROR] /w/CounterTest.java:[10,28] non-static method add(int,int) cannot be referenced
[ERROR] /w/CounterTest.java:[25,9] cannot find symbol
  symbol:   method assertThrows(java.lang.Class<X>)
  location: class com.example.CounterTest
[INFO] 2 errors
[INFO] BUILD FAILURE
[ERROR] Failed to execute goal compiler:testCompile on project counter: Compilation failure: Compilation failure:
[ERROR] /w/CounterTest.java:[10,28] non-static method add(int,int) cannot be referenced
[ERROR] /w/CounterTest.java:[25,9] cannot find symbol
[ERROR]   symbol:   method assertThrows(java.lang.Class<X>)
[ERROR]   location: class com.example.CounterTest
[ERROR] -> [Help 1]
[ERROR]
[ERROR] To see the full stack trace of the errors, re-run Maven with the -e switch.
[ERROR] [Help 1] http://cwiki.apache.org/confluence/display/MAVEN/MojoFailureException
"""


def test_maven_failure_keeps_each_error_once_without_boilerplate():
    condensed = project._condense_maven_output(MAVEN_COMPILE_FAILURE, passed=False)

    assert condensed.count("non-static method add") == 1
    assert condensed.count("cannot find symbol") == 1
    assert "symbol:   method assertThrows" in condensed
    assert "location: class com.example.CounterTest" in condensed
    for noise in ("Help 1", "-e switch", "Failed to execute goal", "BUILD FAILURE"):
        assert noise not in condensed


def test_maven_failure_without_specific_errors_keeps_the_goal_failure():
    log = (
        "[ERROR] Failed to execute goal surefire:test on project p: "
        "Cannot access central in offline mode -> [Help 1]\n"
        "[ERROR] [Help 1] http://example.invalid\n"
    )

    condensed = project._condense_maven_output(log, passed=False)

    assert "Cannot access central in offline mode" in condensed
    assert "Help" not in condensed


def test_maven_success_keeps_only_the_summary_and_falls_back_to_the_tail():
    log = (
        "[INFO] Running com.example.AppTest\n"
        "[INFO] Tests run: 1, Failures: 0, Errors: 0, Skipped: 0\n"
        "[INFO] Total time: 1.0 s\n"
        "[INFO] BUILD SUCCESS\n"
    )
    assert project._condense_maven_output(log, passed=True) == (
        "[INFO] Tests run: 1, Failures: 0, Errors: 0, Skipped: 0\n[INFO] BUILD SUCCESS"
    )
    assert project._condense_maven_output("All green", passed=True) == "All green"


NODE_ASSERTION_FAILURE = """\
TAP version 13
# Subtest: fails
not ok 1 - fails
  ---
  duration_ms: 2.3
  location: '/w/test/bad.test.js:3:1'
  failureType: 'testCodeFailure'
  error: |-
    Expected values to be strictly equal:

    3 !== 4

  code: 'ERR_ASSERTION'
  stack: |-
    TestContext.<anonymous> (file:///w/test/bad.test.js:3:30)
  ...
1..1
# tests 1
# suites 0
# pass 0
# fail 1
# duration_ms 117.3
"""


def test_node_failure_keeps_name_location_and_message_but_not_the_stack():
    condensed = project._condense_node_output(NODE_ASSERTION_FAILURE, passed=False)

    assert "not ok 1 - fails" in condensed
    assert "bad.test.js:3:1" in condensed
    assert "3 !== 4" in condensed
    assert "# fail 1" in condensed
    for noise in ("TestContext", "duration_ms", "ERR_ASSERTION", "TAP version"):
        assert noise not in condensed


def test_node_load_error_keeps_the_stderr_reported_as_comments():
    log = (
        "TAP version 13\n"
        "# file:///w/test/bad.test.js:3\n"
        "# SyntaxError: Unexpected end of input\n"
        "not ok 1 - /w/test/bad.test.js\n"
        "  ---\n"
        "  error: 'test failed'\n"
        "  ...\n"
        "# tests 1\n# pass 0\n# fail 1\n# duration_ms 40\n"
    )

    condensed = project._condense_node_output(log, passed=False)

    assert "SyntaxError: Unexpected end of input" in condensed
    assert "duration_ms" not in condensed


def test_node_success_keeps_passing_names_and_totals():
    log = (
        "TAP version 13\n# Subtest: greet\nok 1 - greet\n  ---\n"
        "  duration_ms: 1.7\n  ...\n1..1\n"
        "# tests 1\n# suites 0\n# pass 1\n# fail 0\n# duration_ms 137\n"
    )
    assert project._condense_node_output(log, passed=True) == (
        "ok 1 - greet\n# tests 1\n# pass 1\n# fail 0"
    )


def test_setup_project_normalizes_camelcase_name(workspace):
    setup_project(language="java", name="MyCalcApp", component="template")

    pom = ET.parse(workspace / "pom.xml")
    assert pom.findtext("{*}artifactId") == "my-calc-app"


def test_run_test_finds_unique_subdirectory_java_project_when_path_omitted(
    workspace, monkeypatch
):
    setup_project(language="java", name="calc", path="calc", component="template")
    recorded: dict[str, object] = {}

    def fake_run(cmd, *, cwd, capture_output, text, timeout, check):
        recorded["cmd"] = cmd
        recorded["cwd"] = cwd
        return subprocess.CompletedProcess(
            cmd, 0, stdout="[INFO] BUILD SUCCESS\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    status, output = dispatch(registry, "run_test", {"language": "java"})

    assert status == HTTPStatus.OK, output
    assert recorded["cwd"] == workspace / "calc"
    assert recorded["cmd"] == ["mvn", "-B", "test"]


def test_run_test_rejects_ambiguous_subdirectory_projects_without_path(workspace):
    setup_project(language="java", name="a", path="proj-a", component="template")
    setup_project(language="java", name="b", path="proj-b", component="template")

    status, message = dispatch(registry, "run_test", {"language": "java"})

    assert status == HTTPStatus.UNPROCESSABLE_ENTITY
    assert "Multiple pom.xml projects found" in message
    assert "proj-a" in message and "proj-b" in message


def test_maven_fatal_pom_error_is_preserved_and_hinted(workspace, monkeypatch):
    pom_error = (
        "[ERROR] [ERROR] Some problems were encountered while processing the POMs:\n"
        "[FATAL] Non-parseable POM /workspace/pom.xml: end tag name </project> "
        "expected @ line 5, column 3\n"
    )

    def fake_run(cmd, *, cwd, capture_output, text, timeout, check):
        return subprocess.CompletedProcess(cmd, 1, stdout=pom_error, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    status, output = dispatch(registry, "run_test", {"language": "java"})

    assert status == HTTPStatus.OK
    assert "Status: FAILED (exit 1)" in output
    assert "Non-parseable POM" in output
    assert "setup_project(language='java'" in output
