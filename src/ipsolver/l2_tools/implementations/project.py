"""Generate project files in the sandbox from the bundled starter templates."""

import keyword
import re
from enum import StrEnum
from pathlib import Path
from textwrap import indent
from typing import Annotated, Literal

from pydantic import Field

from ipsolver.defaults import ToolType

from ._registry import registry
from .files import _resolve_safe_path

_TEMPLATES = Path(__file__).with_name("project_templates")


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


def _starter_files(language: ProjectLanguage, name: str) -> dict[str, str | bytes]:
    """
    Returns a dictionary of relative file paths to their content for the starter files
    of the specified project language. The content is read from the corresponding
    template directory and any placeholders are replaced with the provided project name.
    If the file is not valid UTF-8, it is returned as bytes.
    """
    if not re.fullmatch(r"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*", name):
        raise ValueError(
            "Use a project name starting with a lowercase letter, with lowercase "
            "letters or digits separated by optional hyphens or underscores."
        )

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
        # Installing the harness can leave bytecode alongside the Python starter.
        if "__pycache__" in relative.parts or template.suffix in (".pyc", ".pyo"):
            continue

        # Only copy regular files, not directories, symlinks or bytecode. The template may contain symlinks to
        # other files in the template directory, but we don't want to follow those links when creating
        # the project files.
        if template.is_file(follow_symlinks=False):
            destination = relative.as_posix().replace("__module__", module)
            # Read the template file as bytes and decode it to a string, replacing the placeholder with the project name.
            raw = template.read_bytes()
            try:
                # Decode the bytes to a string and replace the placeholder with the project name.
                files[destination] = raw.decode("utf-8").replace(
                    "__PROJECT_NAME__", name
                )
            except UnicodeDecodeError:
                # If the file is not valid UTF-8, ignore it for safety reasons.
                continue
    return files


def _create_missing(root: Path, files: dict[str, str | bytes]) -> str:
    """
    Create missing files in the specified root directory, preserving existing files and reporting which were kept.
    Used by setup_project and write_project_test to create project files and tests, respectively.
    """
    # Validate the whole layout before creating any files. A link in an existing
    # source or workflow directory must not redirect a write elsewhere.
    for relative in files:
        target = root / relative
        if _resolve_safe_path(str(target)) != target:
            raise ValueError(f"Template path '{relative}' contains a symbolic link.")
        if target.exists() and not target.is_file():
            raise ValueError(f"Expected a regular file at '{target}'.")
        for parent in target.parents:
            if parent.exists() and not parent.is_dir():
                raise NotADirectoryError(f"Expected a directory at '{parent}'.")

    created = []
    kept = []
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)

        # Convert the content to bytes, replacing CRLF with LF and encoding as UTF-8 if it's a string.
        payload = (
            content
            if isinstance(content, bytes)
            else content.replace("\r\n", "\n").encode("utf-8")
        )
        try:
            # Open the target file in exclusive creation mode.
            # If the file already exists, a FileExistsError is raised.
            handle = target.open("xb")
        except FileExistsError:
            kept.append(relative)
            continue

        try:
            with handle:
                handle.write(payload)
        except OSError:
            target.unlink(missing_ok=True)
            raise
        # If the file is created successfully, add it to the list of created files.
        created.append(relative)

    return (
        f"Project directory: {root}\nCreated: {', '.join(created) or 'none'}"
        f"\nKept existing: {', '.join(kept) or 'none'}"
    )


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
    """Create missing project files, preserving existing files and reporting which were kept.

    Use the repository root so GitHub discovers the workflow. CI runs pre-commit and
    the language checks on pushes and pull requests. The sandbox Git tools bypass hooks.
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

    result = _create_missing(root, files)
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
) -> str:
    """Add a test to a scaffolded project. Choose its directory and filename automatically and preserve existing tests."""
    lang = _project_language(language)
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9]*(?:_[a-zA-Z0-9]+)*", name):
        raise ValueError(
            "Use a test subject containing letters, digits and optional underscores."
        )
    if not content.strip():
        raise ValueError("Provide complete test source.")
    root = _resolve_safe_path(path)
    if lang is ProjectLanguage.JAVA:
        class_name = (
            "".join(part[0].upper() + part[1:] for part in name.split("_")) + "Test"
        )
        destination = f"src/test/java/com/example/{class_name}.java"
    elif lang is ProjectLanguage.PYTHON:
        destination = f"tests/test_{name}.py"
    else:
        destination = f"test/{name}.test.js"
    return _create_missing(root, {destination: content})
