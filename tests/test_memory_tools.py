from unittest.mock import Mock

import pytest

from ipsolver.l2_tools.implementations import memory_tools


@pytest.mark.parametrize(
    "tool_name,args",
    [
        ("remember", ("project", "Python")),
        ("forget", ("project",)),
        ("recall", ("Python",)),
    ],
)
@pytest.mark.parametrize("error_type", [OSError, ValueError, RuntimeError])
def test_memory_tools_propagate_operation_errors(
    monkeypatch, tool_name, args, error_type
):
    store = Mock()
    getattr(store, tool_name).side_effect = error_type("Example failure")
    monkeypatch.setattr(memory_tools, "store", store)

    with pytest.raises(error_type, match="Example failure"):
        getattr(memory_tools, tool_name)(*args)
    getattr(store, tool_name).assert_called_once_with(*args)


def test_recall_propagates_errors_while_formatting_results(monkeypatch):
    store = Mock()
    store.recall.return_value = [object()]
    monkeypatch.setattr(memory_tools, "store", store)

    with pytest.raises(AttributeError):
        memory_tools.recall("Python")


@pytest.mark.parametrize(
    "tool_name,args",
    [
        ("remember", ("project", "Python")),
        ("forget", ("project",)),
        ("recall", ("Python",)),
    ],
)
def test_memory_tools_allow_keyboard_interrupt(monkeypatch, tool_name, args):
    store = Mock()
    getattr(store, tool_name).side_effect = KeyboardInterrupt
    monkeypatch.setattr(memory_tools, "store", store)

    with pytest.raises(KeyboardInterrupt):
        getattr(memory_tools, tool_name)(*args)


def test_remember_still_handles_duplicate_keys(monkeypatch):
    store = Mock()
    store.remember.side_effect = memory_tools.DuplicateEntryError("Duplicate")
    monkeypatch.setattr(memory_tools, "store", store)

    result = memory_tools.remember("project", "Python")
    assert isinstance(result, str)
    assert "already exists" in result
