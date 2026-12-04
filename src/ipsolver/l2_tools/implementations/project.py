"""Generate and test project files in the sandbox from the bundled starter templates."""

import keyword
import re
import subprocess
from enum import StrEnum
from pathlib import Path
from textwrap import indent
from typing import Annotated, Literal

from pydantic import Field

from ipsolver.defaults import ToolType

from ._registry import registry
from .files import _resolve_safe_path

_TEMPLATES = Path(__file__).with_name("project_templates")
_TEST_TIMEOUT_SECONDS = 60
_IGNORED_TEMPLATE_PARTS = frozenset(
    {"__pycache__", "target", "node_modules", ".pytest_cache"}
)


# Maven boilerplate that never helps the model fix a failure.
_MAVEN_NOISE = (
    "-> [Help",
    "[Help 1]",
    "To see the full stack trace",
    "Re-run Maven",
    "For more information about the errors",
    "COMPILATION ERROR",
    "See dump files",
)
_MAVEN_FALLBACK_LINES = 30


def _condense_maven_output(output: str, passed: bool) -> str:
    """
    Reduce Maven's verbose log to what is needed to act on it.

    On success only the test summary and build status are kept. On failure the
    error blocks are kept (each with its indented continuation lines such as
    'symbol:' and 'location:'), minus help boilerplate and the second copy of
    every error that Maven repeats in its final goal-failure summary. If nothing
    recognisable is found, the tail of the raw output is returned instead so no
    information is hidden.
    """
    lines = output.splitlines()

    if passed:
        kept = [
            line
            for line in lines
            if "Tests run:" in line or "BUILD" in line or "No tests" in line
        ]
    else:
        blocks: list[list[str]] = []
        current: list[str] | None = None
        for line in lines:
            is_error = line.startswith(("[ERROR]", "[FATAL]"))
            body = (
                line.removeprefix("[ERROR]").removeprefix("[FATAL]")
                if is_error
                else line
            )
            indented = body.startswith("  ") and bool(body.strip())
            if is_error and not indented:
                text = body.strip()
                noisy = text.startswith(_MAVEN_NOISE)
                line = re.sub(r"\s*-> \[Help \d+\]$", "", line)
                current = [line] if text and not noisy else None
                if current is not None:
                    blocks.append(current)
            elif indented and current is not None:
                current.append(line)
            else:
                current = None

        seen: set[tuple[str, ...]] = set()
        errors: list[str] = []
        goal_failures: list[str] = []
        for block in blocks:
            key = tuple(
                item.removeprefix("[ERROR]").removeprefix("[FATAL]").strip()
                for item in block
            )
            if key in seen:
                continue
            seen.add(key)
            target = (
                goal_failures if key[0].startswith("Failed to execute goal") else errors
            )
            target.extend(block)
        # The goal-failure line only matters when nothing more specific was reported,
        # e.g. an unresolvable artifact or a plugin error.
        kept = errors or goal_failures

    if not kept:
        kept = lines[-_MAVEN_FALLBACK_LINES:]
    return "\n".join(kept)


_NODE_SUMMARY = re.compile(r"# (tests|pass|fail)\b")
_NODE_BOOKKEEPING = re.compile(
    r"# (Subtest:|tests\b|suites\b|pass\b|fail\b|cancelled\b|skipped\b|todo\b|duration_ms\b)"
)


def _condense_node_output(output: str, passed: bool) -> str:
    """
    Reduce node:test's TAP output to what is needed to act on it.

    On success only the passing test names and the totals are kept. On failure each
    failing test keeps its name, location and error message, while the stack trace,
    timings and the other YAML bookkeeping are dropped. Other '# ' comment lines are
    kept because node reports a test file's stderr (e.g. syntax errors) that way. If
    nothing recognisable is found, the tail of the raw output is returned instead.
    """
    lines = output.splitlines()
    summary = [line for line in lines if _NODE_SUMMARY.match(line)]

    if passed:
        kept = [line for line in lines if line.startswith("ok ")] + summary
    else:
        kept = []
        in_error = False
        error_indent = 0
        for line in lines:
            text = line.strip()
            indent = len(line) - len(line.lstrip())
            if text.startswith(("not ok ", "location:")):
                kept.append(line)
                in_error = False
            elif text.startswith("error:"):
                kept.append(re.sub(r"\s*\|-?$", "", line))
                in_error, error_indent = True, indent
            elif in_error and (not text or indent > error_indent):
                # Blank lines inside an error message neither end it nor are kept.
                if text:
                    kept.append(line)
            else:
                in_error = False
                if line.startswith("# ") and not _NODE_BOOKKEEPING.match(line):
                    kept.append(line)
        kept += summary

    if not kept:
        kept = lines[-_MAVEN_FALLBACK_LINES:]
    return "\n".join(kept)


class ProjectLanguage(StrEnum):
    JAVA = "java"
    PYTHON = "python"
    JAVASCRIPT = "javascript"


def _project_language(language: str) -> ProjectLanguage:
    normalized = language.strip().lower()
    if normalized in ("js", "node", "node.js", "nodejs", "npm"):
        return ProjectLanguage.JAVASCRIPT
    try:
        return ProjectLanguage(normalized)
    except ValueError:
        raise ValueError(
            f"Choose a project language: {', '.join(ProjectLanguage)}."
        ) from None


def _validate_test_subject(name: str) -> str:
    cleaned = name.strip()
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9]*(?:_[a-zA-Z0-9]+)*", cleaned):
        raise ValueError(
            "Use a test subject containing letters, digits and optional underscores."
        )
    return cleaned


def _java_test_class_name(subject: str) -> str:
    """Convert 'shopping_cart' or 'ShoppingCartTest' into 'ShoppingCartTest'."""
    if subject.endswith("Test") and "_" not in subject and subject[0].isupper():
        return subject
    base = subject.removesuffix("_test")
    return "".join(part[0].upper() + part[1:] for part in base.split("_")) + "Test"


def _test_relative_path(language: ProjectLanguage, subject: str) -> tuple[str, str]:
    """Return (relative_test_path, java_class_name_or_empty) for a validated subject."""
    if language is ProjectLanguage.JAVA:
        class_name = _java_test_class_name(subject)
        return f"src/test/java/com/example/{class_name}.java", class_name
    if language is ProjectLanguage.PYTHON:
        stem = (
            subject[5:] if subject.startswith("test_") and len(subject) > 5 else subject
        )
        return f"tests/test_{stem}.py", ""
    stem = subject[:-5] if subject.endswith("_test") and len(subject) > 5 else subject
    return f"test/{stem}.test.js", ""


def _normalize_project_name(name: str) -> str:
    """Normalize valid CamelCase/mixed-case project names to lowercase kebab-case."""
    cleaned = name.strip()
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9]*(?:[-_][a-zA-Z0-9]+)*", cleaned):
        raise ValueError(
            "Use a project name starting with a letter, with letters or digits "
            "separated by optional hyphens or underscores."
        )
    return re.sub(r"([a-z0-9])([A-Z])", r"\1-\2", cleaned).lower()


def _starter_files(language: ProjectLanguage, name: str) -> dict[str, str | bytes]:
    """
    Returns a dictionary of relative file paths to their content for the starter files
    of the specified project language. The content is read from the corresponding
    template directory and any placeholders are replaced with the provided project name.
    If the file is not valid UTF-8, it is returned as bytes.
    """
    name = _normalize_project_name(name)

    # E.g. a project named "my-app" keeps that name in its manifest and imports as "my_app" in Python
    module = name.replace("-", "_")
    if language is ProjectLanguage.PYTHON and keyword.iskeyword(module):
        raise ValueError(
            f"'{module}' is a Python keyword. Choose another project name."
        )

    directory = _TEMPLATES / language
    files: dict[str, str | bytes] = {}
    for template in sorted(directory.rglob("*")):
        relative = template.relative_to(directory)
        # Installing or testing templates locally can leave cache/build directories alongside starters.
        if not _IGNORED_TEMPLATE_PARTS.isdisjoint(
            relative.parts
        ) or template.suffix in (".pyc", ".pyo"):
            continue

        # Only copy regular files, not directories, symlinks or bytecode.
        if template.is_file(follow_symlinks=False):
            destination = relative.as_posix().replace("__module__", module)
            raw = template.read_bytes()
            try:
                files[destination] = raw.decode("utf-8").replace(
                    "__PROJECT_NAME__", name
                )
            except UnicodeDecodeError:
                continue
    return files


def _create_missing(
    root: Path, files: dict[str, str | bytes], *, overwrite: bool = False
) -> str:
    """
    Create project files in the specified root directory, preserving existing files
    unless `overwrite=True` and reporting which were created, updated, or kept.
    """
    # Validate the whole layout before creating any files. A link in an existing
    # source or workflow directory must not redirect a write elsewhere.
    for relative in files:
        target = root / relative
        resolved = _resolve_safe_path(str(target))
        if not resolved.is_relative_to(root):
            raise ValueError(f"Template path '{relative}' escapes project root.")

        current = root
        for part in Path(relative).parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(
                    f"Template path '{relative}' contains a symbolic link."
                )
        if target.exists() and not target.is_file():
            raise ValueError(f"Expected a regular file at '{target}'.")
        for parent in target.parents:
            if parent == root:
                break
            if parent.exists() and not parent.is_dir():
                raise NotADirectoryError(f"Expected a directory at '{parent}'.")

    created: list[str] = []
    updated: list[str] = []
    kept: list[str] = []

    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)

        payload = (
            content
            if isinstance(content, bytes)
            else content.replace("\r\n", "\n").encode("utf-8")
        )
        existed = target.exists()
        if existed and not overwrite:
            kept.append(relative)
            continue

        mode = "wb" if overwrite else "xb"
        try:
            handle = target.open(mode)
        except FileExistsError:
            kept.append(relative)
            continue

        try:
            with handle:
                handle.write(payload)
        except OSError:
            if not existed:
                target.unlink(missing_ok=True)
            raise

        if existed:
            updated.append(relative)
        else:
            created.append(relative)

    lines = [
        f"Project directory: {root}",
        f"Created: {', '.join(created) or 'none'}",
    ]
    if updated:
        lines.append(f"Updated: {', '.join(updated)}")
    lines.append(f"Kept existing: {', '.join(kept) or 'none'}")
    return "\n".join(lines)


@registry.register(ToolType.PROJECT)
def setup_project(
    language: Annotated[
        str,
        Field(
            description="java (Maven), python, or javascript (npm). Optional for pre-commit alone."
        ),
    ] = "",
    name: Annotated[
        str,
        Field(description="Package or artifact name for a new project, e.g. my-app."),
    ] = "app",
    path: Annotated[
        str,
        Field(
            description="Omit to use the workspace root. Supply only the project destination requested by the user. The template creates src inside it."
        ),
    ] = ".",
    component: Annotated[
        Literal["all", "template", "pre-commit", "ci"],
        Field(
            description="Generate everything, just the language template, just hooks, or CI with its hooks."
        ),
    ] = "all",
) -> str:
    """Scaffold a new Java, Python, or JavaScript project from the built-in templates.

    Always call this tool instead of write_file to generate pom.xml, pyproject.toml,
    package.json, starter source, tests, pre-commit hooks, and GitHub Actions CI,
    preserving any existing files. Use the repository root so GitHub discovers the
    workflow; the sandbox Git tools bypass local hooks.
    """
    if component not in ("all", "template", "pre-commit", "ci"):
        raise ValueError("Choose a component: all, template, pre-commit, or ci.")
    root = _resolve_safe_path(path)
    files: dict[str, str | bytes] = {}
    if component != "pre-commit":
        project_language = _project_language(language)

        if component in ("all", "template"):
            files = _starter_files(project_language, name)
        if component in ("all", "ci"):
            workflow = (_TEMPLATES / "ci.yml").read_text(encoding="utf-8")
            steps = (_TEMPLATES / "ci" / f"{project_language}.yml").read_text(
                encoding="utf-8"
            )
            # Match the indentation of the existing steps in the shared workflow.
            files[".github/workflows/ci.yml"] = workflow + indent(steps, "      ")

    if component != "template":
        files[".pre-commit-config.yaml"] = (_TEMPLATES / "pre-commit.yaml").read_text(
            encoding="utf-8"
        )

    project_path = root.joinpath(f"{name}")
    # Initilalize the project directory if it doesn't exist, but don't overwrite an existing one.
    if not project_path.exists():
        project_path.mkdir(parents=True, exist_ok=True)
    result = _create_missing(root, files, overwrite=False)
    if ".pre-commit-config.yaml" in files:
        result += "\nTo enable local hooks in a Git checkout, run: pre-commit install"
    return result


@registry.register(ToolType.PROJECT)
def write_project_test(
    language: Annotated[
        str,
        Field(
            description="java (JUnit Jupiter), python (unittest), or javascript (node:test)."
        ),
    ],
    name: Annotated[
        str,
        Field(
            description="Test subject without a path or extension, e.g. calculator or shopping_cart."
        ),
    ],
    content: Annotated[
        str,
        Field(
            description="Complete test source. For Java use package com.example and a class such as ShoppingCartTest for shopping_cart."
        ),
    ],
    path: Annotated[
        str,
        Field(
            description="Project root relative to the workspace. Omit for the workspace root."
        ),
    ] = ".",
    overwrite: Annotated[
        bool,
        Field(
            description="Set true to replace an existing test file instead of preserving it."
        ),
    ] = False,
) -> str:
    """Add or update a test in a scaffolded project, choosing its directory and filename automatically.

    Read the source file under test first and call its API exactly as defined (static
    vs instance methods, constructors, parameter types), and import everything the
    test uses (e.g. every JUnit assertion).
    """
    lang = _project_language(language)
    subject = _validate_test_subject(name)
    if not content.strip():
        raise ValueError("Provide complete test source.")
    root = _resolve_safe_path(path)
    destination, _ = _test_relative_path(lang, subject)
    return _create_missing(root, {destination: content}, overwrite=overwrite)


_PROJECT_MANIFESTS: dict[ProjectLanguage, str] = {
    ProjectLanguage.JAVA: "pom.xml",
    ProjectLanguage.PYTHON: "pyproject.toml",
    ProjectLanguage.JAVASCRIPT: "package.json",
}


def _resolve_test_project_root(
    root: Path, lang: ProjectLanguage, path: str, destination: str = ""
) -> Path:
    """Locate a unique subdirectory project when `path` is omitted ('.')."""
    if path.strip() not in ("", "."):
        return root
    manifest = _PROJECT_MANIFESTS[lang]
    if (root / manifest).is_file() or (destination and (root / destination).is_file()):
        return root

    candidates = [
        p.parent
        for p in sorted(root.rglob(manifest))
        if _IGNORED_TEMPLATE_PARTS.isdisjoint(p.parts)
        and ".git" not in p.parts
        and ".venv" not in p.parts
    ]
    if destination:
        matching = [c for c in candidates if (c / destination).is_file()]
        if matching:
            candidates = matching
        elif not candidates:
            candidates = [
                d
                for d in sorted(root.iterdir())
                if d.is_dir()
                and not d.name.startswith(".")
                and (d / destination).is_file()
            ]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        found = ", ".join(c.relative_to(root).as_posix() for c in candidates)
        raise FileNotFoundError(
            f"Multiple {manifest} projects found ({found}); specify 'path'."
        )
    return root


@registry.register(ToolType.PROJECT)
def run_test(
    language: Annotated[
        str,
        Field(
            description="java (JUnit Jupiter), python (unittest), or javascript (node:test)."
        ),
    ],
    name: Annotated[
        str,
        Field(
            description="Test subject without a path or extension, e.g. calculator, shopping_cart, or ShoppingCartTest. Omit to run all tests."
        ),
    ] = "",
    path: Annotated[
        str,
        Field(
            description="Project root relative to the workspace. Omit for the workspace root."
        ),
    ] = ".",
) -> str:
    """Run a specific test (or the full test suite if `name` is omitted) in a scaffolded project."""
    lang = _project_language(language)
    root = _resolve_safe_path(path)
    if not root.is_dir():
        raise FileNotFoundError(f"Project directory '{root}' does not exist.")

    if name.strip():
        subject = _validate_test_subject(name)
        destination, class_name = _test_relative_path(lang, subject)
        root = _resolve_test_project_root(root, lang, path, destination)
        if not (root / destination).is_file():
            raise FileNotFoundError(f"Test file '{destination}' does not exist.")

        if lang is ProjectLanguage.JAVA:
            cmd = ["mvn", "-B", "test", f"-Dtest={class_name}"]
        elif lang is ProjectLanguage.PYTHON:
            cmd = ["python3", "-B", "-m", "unittest", destination]
        else:
            cmd = ["node", "--test", destination]
    else:
        root = _resolve_test_project_root(root, lang, path)
        if lang is ProjectLanguage.JAVA:
            cmd = ["mvn", "-B", "test"]
        elif lang is ProjectLanguage.PYTHON:
            cmd = ["python3", "-B", "-m", "unittest", "discover", "-s", "tests"]
        else:
            cmd = ["node", "--test"]

    try:
        completed = subprocess.run(
            cmd,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=_TEST_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Test runner '{cmd[0]}' is not installed in the sandbox."
        ) from exc
    except subprocess.TimeoutExpired:
        return f"FAILED (timed out after {_TEST_TIMEOUT_SECONDS}s): {' '.join(cmd)}"

    output = "\n".join(
        part.strip() for part in (completed.stdout, completed.stderr) if part.strip()
    )
    if lang is ProjectLanguage.JAVA:
        output = _condense_maven_output(output, completed.returncode == 0)
        if completed.returncode != 0 and (
            not (root / "pom.xml").is_file()
            or "there is no POM" in output
            or "Non-parseable POM" in output
        ):
            output = (
                f"{output}\nHint: Ensure 'path' points to the directory containing a "
                "valid pom.xml, or scaffold one with setup_project(language='java', ...)."
            ).strip()
    elif lang is ProjectLanguage.JAVASCRIPT:
        output = _condense_node_output(output, completed.returncode == 0)
    status = (
        "PASSED"
        if completed.returncode == 0
        else f"FAILED (exit {completed.returncode})"
    )
    return f"Command: {' '.join(cmd)}\nStatus: {status}\n{output}".strip()
