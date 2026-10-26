from pathlib import Path

import pytest

from ipsolver.l4_memory.memory_store import MemoryStore


@pytest.fixture
def empty_store(tmp_path: Path) -> MemoryStore:
    """Provides a new, empty MemoryStore backed by a temporary file."""
    test_file = tmp_path / "test_memory.json"
    return MemoryStore(str(test_file))


def test_remember_saves_new_fact(empty_store: MemoryStore):
    test_key = "project"
    test_fact = "Python agent harness"
    result = empty_store.remember(test_key, test_fact)

    # Check if 'result' is not None and contains the correct data
    assert result
    assert result.title == test_key
    assert result.fact == test_fact

    # Check if the key exists in the empty_store.memories dictionary
    assert test_key in empty_store.memories

    # Check if the dictionary holds the exact same fact we just passed in
    assert empty_store.memories[test_key].fact == test_fact


def test_remember_prevents_duplicate_keys(empty_store: MemoryStore):
    test_key = "project"
    test_fact = "Python agent harness"
    test_fact_2 = "Python agent harness 2"

    empty_store.remember(test_key, test_fact)
    duplicate_result = empty_store.remember(test_key, test_fact_2)

    # Check if 'duplicate_result' is None
    assert not duplicate_result

    # Check if the fact in the dictionary was not overwritten by the new fact
    assert empty_store.memories[test_key].fact == test_fact


def test_forget_removes_existing_key(empty_store: MemoryStore):
    test_key = "project"
    empty_store.remember(test_key, "Python agent harness")

    result = empty_store.forget(test_key)

    # Check if forgetting an existing key returns True
    assert result

    # Check if the key was actually removed from the dictionary
    assert test_key not in empty_store.memories


def test_forget_returns_false_for_missing_key(empty_store: MemoryStore):
    result = empty_store.forget("non_existent_key")

    # Check if forgetting a missing key safely returns False
    assert not result


def test_recall_finds_matching_query_case_insensitive(empty_store: MemoryStore):
    empty_store.remember("user_name", "My name is André")
    empty_store.remember("project_stack", "Python")
    empty_store.remember("hobby", "André likes gym")

    results = empty_store.recall("ANDRÉ")

    # Check if it returns exactly two matching records despite the uppercase query
    assert len(results) == 2

    # Check if the returned records match the expected keys
    recalled_keys = [record.title for record in results]
    assert "user_name" in recalled_keys
    assert "hobby" in recalled_keys


def test_recall_returns_empty_list_for_no_matches(empty_store: MemoryStore):
    empty_store.remember("project", "Agent harness")

    results = empty_store.recall("java")

    # Check if searching for a non-existent string returns an empty list
    assert not results


def test_get_memory_context_formats_correctly(empty_store: MemoryStore):
    empty_store.remember("name", "André")
    empty_store.remember("role", "Developer")

    context = empty_store.get_memory_context()

    # Check if the context string contains the correctly formatted keys and facts
    assert "[name]: André" in context
    assert "[role]: Developer" in context


def test_get_memory_context_empty_state(empty_store: MemoryStore):
    context = empty_store.get_memory_context()

    # Check if an empty store returns the correct fallback message
    assert context == "No memories saved yet"


def test_persistence_across_instances(empty_store: MemoryStore):
    test_key = "name"
    test_fact = "André"
    empty_store.remember(test_key, test_fact)

    reloaded_store = MemoryStore(str(empty_store.memories_file))

    # Check if the new instance automatically loaded the key from the JSON file
    assert test_key in reloaded_store.memories

    # Check if the loaded record holds the exact same fact we saved earlier
    assert reloaded_store.memories[test_key].fact == test_fact
