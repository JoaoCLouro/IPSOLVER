# pyright: reportPrivateUsage=false
"""
Unit tests for request parsing and argument coercion in the sandbox server.

The model is a small LLM that often sends "60" for an integer or a JSON string
for a list, so the accepted/rejected tables below are the contract that keeps
those calls working without letting real mistakes through.
"""

import json
from typing import Any

import pytest

from ipsolver.l1_connection_shell import sandbox
from ipsolver.l2_tools.registry import ToolExecutionError

NAN = float("nan")
INF = float("inf")


def accepted(json_type: str, value: object, expected: object) -> Any:
    return pytest.param(json_type, value, expected, id=f"{json_type}<-{value!r}")


def rejected(json_type: str, value: object) -> Any:
    return pytest.param(json_type, value, id=f"{json_type}<-{value!r}")


# ===========================
# _coerce: one value, one type
# ===========================

# List values so that pytest can generate a test name for each one.
ACCEPTED = [
    # boolean
    accepted("boolean", True, True),
    accepted("boolean", False, False),
    accepted("boolean", "true", True),
    accepted("boolean", "TRUE", True),
    accepted("boolean", " False ", False),
    # integer
    accepted("integer", 5, 5),
    accepted("integer", 0, 0),
    accepted("integer", -3, -3),
    accepted("integer", 60.0, 60),
    accepted("integer", "60", 60),
    accepted("integer", " 60 ", 60),
    accepted("integer", "-7", -7),
    # number
    accepted("number", 1, 1.0),
    accepted("number", 1.5, 1.5),
    accepted("number", "1.5", 1.5),
    accepted("number", " 2 ", 2.0),
    accepted("number", "1e3", 1000.0),
    # string
    accepted("string", "text", "text"),
    accepted("string", "", ""),
    accepted("string", 5, "5"),
    accepted("string", 1.5, "1.5"),
    accepted("string", [1, "a"], '[1, "a"]'),
    accepted("string", {"a": True}, '{"a": true}'),
    # array
    accepted("array", [1, 2], [1, 2]),
    accepted("array", [], []),
    accepted("array", '["a", "b"]', ["a", "b"]),
    accepted("array", "[]", []),
    # object
    accepted("object", {"a": 1}, {"a": 1}),
    accepted("object", '{"a": 1}', {"a": 1}),
]


# Will utilize the ACCEPTED list values as inputs to the tested function
@pytest.mark.parametrize("json_type, value, expected", ACCEPTED)
def test_coerce_accepts_and_converts(json_type: str, value: object, expected: object):
    result = sandbox._coerce("arg", value, json_type)

    assert result == expected
    # 60.0 == 60 and True == 1, so the type has to be checked separately
    assert type(result) is type(expected)


# Same logic as with ACCEPTED
REJECTED = [
    # boolean
    rejected("boolean", "yes"),
    rejected("boolean", 1),
    rejected("boolean", 0),
    rejected("boolean", ""),
    rejected("boolean", None),
    rejected("boolean", []),
    # integer
    rejected("integer", True),
    rejected("integer", False),
    rejected("integer", 60.5),
    rejected("integer", "60.5"),
    rejected("integer", "1e3"),
    rejected("integer", "banana"),
    rejected("integer", ""),
    rejected("integer", INF),
    rejected("integer", NAN),
    rejected("integer", None),
    rejected("integer", [1]),
    rejected("integer", {"a": 1}),
    # number
    rejected("number", True),
    rejected("number", "banana"),
    rejected("number", "nan"),
    rejected("number", "inf"),
    rejected("number", NAN),
    rejected("number", INF),
    rejected("number", None),
    rejected("number", []),
    # string
    rejected("string", None),
    rejected("string", True),
    rejected("string", False),
    # array
    rejected("array", {"a": 1}),
    rejected("array", '{"a": 1}'),
    rejected("array", "not json"),
    rejected("array", "5"),
    rejected("array", None),
    rejected("array", 5),
    # object
    rejected("object", [1]),
    rejected("object", "[1]"),
    rejected("object", "text"),
    rejected("object", None),
]


@pytest.mark.parametrize("json_type, value", REJECTED)
def test_coerce_rejects_guesses(json_type: str, value: object):
    with pytest.raises(ToolExecutionError):
        sandbox._coerce("arg", value, json_type)


def test_coerce_error_names_the_argument_the_type_and_the_value():
    with pytest.raises(ToolExecutionError) as excinfo:
        sandbox._coerce("timeout", "banana", "integer")

    message = str(excinfo.value)
    assert "'timeout'" in message
    assert "integer" in message
    assert "banana" in message


def test_coerce_error_truncates_long_values():
    # One huge argument must not flood the model's small context window
    with pytest.raises(ToolExecutionError) as excinfo:
        sandbox._coerce("timeout", "x" * 5_000, "integer")

    assert len(str(excinfo.value)) < 200


@pytest.mark.parametrize("json_type, value, expected", ACCEPTED)
def test_coerce_is_idempotent(json_type: str, value: object, expected: object):
    # A converted value is already the right type, so converting it again must
    # change nothing. Catches a conversion that does not really reach the type.
    again = sandbox._coerce("arg", expected, json_type)

    assert again == expected
    assert type(again) is type(expected)


# ==================
# Problematic inputs
# ==================


@pytest.mark.xfail(
    strict=True,
    reason="A huge int escapes as OverflowError (number) or ValueError (Python's "
    "4300-digit limit, hit by str() and by repr() inside the error message).",
)
@pytest.mark.parametrize(
    "json_type", ["boolean", "number", "string", "array", "object"]
)
def test_coerce_turns_a_huge_integer_into_tool_execution_error(json_type: str):
    # accepting it (json_type="integer") is fine and is not part of this test
    with pytest.raises(ToolExecutionError):
        sandbox._coerce("arg", 10**5000, json_type)


@pytest.mark.xfail(
    strict=True,
    reason="Deeply nested JSON text raises RecursionError inside json.loads.",
)
@pytest.mark.parametrize("json_type", ["array", "object"])
def test_coerce_turns_deeply_nested_json_text_into_tool_execution_error(json_type: str):
    with pytest.raises(ToolExecutionError):
        sandbox._coerce("arg", "[" * 100_000, json_type)


# ============================
# _parse: the structure only
# ============================


def test_parse_returns_name_and_arguments():
    raw = json.dumps({"name": "run_command", "arguments": {"command": "ls"}}).encode()

    assert sandbox._parse(raw) == ("run_command", {"command": "ls"})


def test_parse_defaults_missing_arguments_to_empty():
    assert sandbox._parse(b'{"name": "ping"}') == ("ping", {})


def test_parse_does_not_convert_values():
    # Conversion needs the tool's schema, so it happens later, in dispatch
    raw = b'{"name": "t", "arguments": {"timeout": "60"}}'

    assert sandbox._parse(raw) == ("t", {"timeout": "60"})


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"not json", id="not-json"),
        pytest.param(b'{"name": "t"', id="truncated"),
        pytest.param(b"\xff\xfe", id="not-utf8"),
    ],
)
def test_parse_rejects_undecodable_bodies_with_value_error(raw: bytes):
    # json.JSONDecodeError and UnicodeDecodeError are both ValueErrors
    with pytest.raises(ValueError):
        sandbox._parse(raw)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param([], id="list"),
        pytest.param("text", id="string"),
        pytest.param(5, id="number"),
        pytest.param(None, id="null"),
        pytest.param({}, id="no-name"),
        pytest.param({"name": 5, "arguments": {}}, id="name-not-string"),
        pytest.param({"name": None}, id="name-null"),
        pytest.param({"name": "t", "arguments": []}, id="arguments-list"),
        pytest.param({"name": "t", "arguments": "ls"}, id="arguments-string"),
        pytest.param({"name": "t", "arguments": None}, id="arguments-null"),
    ],
)
def test_parse_rejects_a_malformed_structure_with_type_error(body: object):
    # Documented in _parse's docstring: the structure is wrong, not the JSON
    with pytest.raises(TypeError):
        sandbox._parse(json.dumps(body).encode())


def test_parse_accepts_an_empty_name_and_leaves_rejection_to_dispatch():
    assert sandbox._parse(b'{"name": "", "arguments": {}}') == ("", {})


def test_parse_ignores_extra_top_level_keys():
    assert sandbox._parse(b'{"name": "t", "arguments": {}, "extra": 1}') == ("t", {})


def test_parse_lets_non_finite_numbers_through_for_coerce_to_reject():
    _, args = sandbox._parse(b'{"name": "t", "arguments": {"x": NaN}}')
    assert args["x"] != args["x"]  # NaN is the only value not equal to itself


@pytest.mark.xfail(
    strict=True, reason="RecursionError escapes: neither ValueError nor TypeError"
)
def test_parse_turns_deep_nesting_into_a_bad_request():
    with pytest.raises((ValueError, TypeError)):
        sandbox._parse(b"[" * 100_000)
