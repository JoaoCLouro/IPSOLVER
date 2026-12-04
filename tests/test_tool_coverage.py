"""Keep the registry and ToolType in step with each other.

Tool selection hands schemas to the model by type, so a tool that is filed under
the wrong type, or under two, would be offered when it shouldn't be or never at all.
"""

import pytest

from ipsolver.defaults import ToolType, tool_type_from_input
from ipsolver.l2_tools.implementations._registry import registry

# ALL is the selector's fallback ("every tool"), not a bucket that tools register under.
SPECIFIC_TYPES = [tool_type for tool_type in ToolType if tool_type is not ToolType.ALL]


def names(schemas: list[dict[str, object]]) -> list[str]:
    return [schema["function"]["name"] for schema in schemas]


def test_tool_types_are_distinct_members():
    # Members with equal values become aliases of one member, and iteration hides them.
    assert len(ToolType.__members__) == len(list(ToolType))


@pytest.mark.parametrize("tool_type", list(ToolType), ids=lambda t: t.name)
def test_every_tool_type_has_a_recommendation_prompt(tool_type):
    assert tool_type.value.strip(), f"ToolType.{tool_type.name} has no prompt text"


@pytest.mark.parametrize("tool_type", SPECIFIC_TYPES, ids=lambda t: t.name)
def test_every_specific_type_has_registered_tools(tool_type):
    assert registry.get_schemas_for_tool_type(tool_type), (
        f"no tools are registered under {tool_type.name}, so selecting it offers nothing"
    )


def test_no_tools_are_registered_under_all():
    assert registry.get_schemas_for_tool_type(ToolType.ALL) == []


def test_every_schema_is_filed_under_exactly_one_type():
    everything = sorted(names(registry.get_schemas()))
    by_type = sorted(
        name
        for tool_type in ToolType
        for name in names(registry.get_schemas_for_tool_type(tool_type))
    )

    assert by_type == everything


@pytest.mark.parametrize(
    ("tool_name", "tool_type"),
    [
        ("git_status", ToolType.GIT),
        ("git_commit", ToolType.GIT),
        ("initialize_repository", ToolType.GIT),
        ("read_file", ToolType.FILES),
        ("delete_directory", ToolType.FILES),
        ("run_command", ToolType.COMMAND),
        ("setup_project", ToolType.PROJECT),
        ("write_project_test", ToolType.PROJECT),
        ("remember", ToolType.MEMORY),
        ("recall", ToolType.MEMORY),
    ],
)
def test_representative_tools_are_filed_under_the_right_type(tool_name, tool_type):
    assert tool_name in names(registry.get_schemas_for_tool_type(tool_type))


def test_project_setup_is_available_alongside_git_tools_for_a_mixed_request():
    selected = tool_type_from_input(
        "Configure CI, commit the changes and show git status"
    )

    assert ToolType.PROJECT in selected
    assert ToolType.GIT in selected


@pytest.mark.parametrize(
    "prompt",
    [
        "Create a JavaScript project",
        "Create a JavaScript app",
        "Create a JS app",
        "Set up a Node.js application",
        "Create an app using JavaScript",
    ],
)
def test_javascript_scaffolding_offers_project_setup_first(prompt):
    selected = tool_type_from_input(prompt)

    assert selected[0] is ToolType.PROJECT
    assert ToolType.COMMAND not in selected


def test_javascript_file_and_script_requests_keep_their_own_tools():
    assert tool_type_from_input("Read a JavaScript file") == [ToolType.FILES]
    assert tool_type_from_input("Run a JavaScript script") == [ToolType.COMMAND]


def test_writing_unit_tests_offers_project_tools():
    assert ToolType.PROJECT in tool_type_from_input("Write unit tests for the cart")


@pytest.mark.parametrize(
    "prompt",
    [
        "What is 2+2?",
        "Explain how recursion works",
        "Already done, thanks",
        "Show me an example of a Python class",
    ],
)
def test_conversational_prompts_do_not_attach_tools(prompt):
    assert tool_type_from_input(prompt) == []


@pytest.mark.parametrize(
    "prompt",
    [
        "List files in the workspace",
        "Create a directory",
        "Inspect README.md",
        "Read src/main.py",
    ],
)
def test_file_and_directory_prompts_only_select_files(prompt):
    assert tool_type_from_input(prompt) == [ToolType.FILES]


def test_snake_case_tool_names_still_match_their_type():
    assert tool_type_from_input("Call git_status") == [ToolType.GIT]


@pytest.mark.parametrize(
    "prompt",
    [
        "Create a new Java app",
        "Create a Python package",
        "Create a calculator in Java",
        "Run mvn test",
    ],
)
def test_java_and_python_project_and_maven_prompts_offer_project_first(prompt):
    selected = tool_type_from_input(prompt)

    assert selected[0] is ToolType.PROJECT


def test_file_and_script_prompts_with_language_do_not_trigger_project_scaffolding():
    assert tool_type_from_input("Create a JavaScript file") == [ToolType.FILES]
    assert ToolType.PROJECT not in tool_type_from_input("Run a Python script")
