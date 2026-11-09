from pathlib import Path

import pytest

from ipsolver.l4_memory.memory_store import DuplicateEntryError, MemoryStore


@pytest.fixture(scope="function")
def empty_store(tmp_path: Path) -> MemoryStore:
    """Provides a new, empty MemoryStore backed by a temporary file."""
    test_file = tmp_path / "test_memory.json"
    return MemoryStore(str(test_file))


def test_remember_saves_new_fact(empty_store: MemoryStore):
    test_title = "project"
    test_fact = "Python agent harness"
    result = empty_store.remember(test_title, test_fact)

    # Check if 'result' contains the correct data
    assert result.title == test_title
    assert result.fact == test_fact
    # Check if the title exists in the empty_store._memories dictionary
    assert test_title in empty_store._memories  # type: ignore
    assert empty_store._memories[test_title].title == test_title  # type: ignore
    assert empty_store._memories[test_title].fact == test_fact  # type: ignore


def test_remember_prevents_duplicate_keys(empty_store: MemoryStore):
    test_title = "project"
    test_fact = "Python agent harness"
    test_fact_2 = "Python agent harness 2"

    empty_store.remember(test_title, test_fact)

    # Check if attempting to save a duplicate title raises DuplicateEntryError
    with pytest.raises(DuplicateEntryError):
        empty_store.remember(test_title, test_fact_2)

    # Check if the fact in the dictionary was not overwritten by the new fact
    assert empty_store._memories[test_title].fact == test_fact  # type: ignore


def test_forget_removes_existing_key(empty_store: MemoryStore):
    test_title = "project"
    empty_store.remember(test_title, "Python agent harness")

    result = empty_store.forget(test_title)

    # Check if forgetting an existing key returns True
    assert result

    # Check if the title was actually removed from the dictionary
    assert test_title not in empty_store._memories  # type: ignore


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

    context = empty_store.get_full_memory_context()

    # Check if the context string contains the correctly formatted keys and facts
    assert "[name]: André" in context
    assert "[role]: Developer" in context


def test_get_memory_context_empty_state(empty_store: MemoryStore):
    context = empty_store.get_full_memory_context()

    # Check if an empty store returns the correct fallback message
    assert context == "No memories saved yet"


def test_persistence_across_instances(empty_store: MemoryStore):
    test_title = "name"
    test_fact = "André"
    empty_store.remember(test_title, test_fact)

    reloaded_store = MemoryStore(str(empty_store._memories_file))  # type: ignore

    # Check if the new instance automatically loaded the title from the JSON file
    assert test_title in reloaded_store._memories  # type: ignore

    # Check if the loaded record holds the exact same fact we saved earlier
    assert reloaded_store._memories[test_title].fact == test_fact  # type: ignore


def test_loads_integer_keyed_conversations_with_their_original_title(tmp_path: Path):
    import json

    path = tmp_path / "memory.json"
    messages = [{"role": "user", "content": "Remember André"}]
    path.write_text(
        json.dumps(
            {
                "7": {
                    "title": "Project discussion",
                    "session_id": "session-1",
                    "started_at": "2026-11-09T12:00:00+00:00",
                    "last_updated_at": "2026-11-09T12:00:00+00:00",
                    "messages": messages,
                }
            }
        )
    )

    store = MemoryStore(str(path))
    (record,) = store.recall("André")
    assert record.title == "Project discussion"
    assert record.session_id == "session-1"
    assert json.loads(record.fact) == messages

    store.remember("New fact", "Python")
    saved = json.loads(path.read_text())
    assert set(saved) == {"Project discussion", "New fact"}
    assert MemoryStore(str(path)).recall("André")[0] == record


def test_failed_save_keeps_existing_file_and_memory(
    empty_store: MemoryStore, monkeypatch
):
    from ipsolver.l4_memory import memory_store

    empty_store.remember("Existing", "Keep this")

    def fail_replace(*args):
        raise OSError("Cannot replace file")

    monkeypatch.setattr(memory_store.os, "replace", fail_replace)
    with pytest.raises(OSError):
        empty_store.remember("New", "Do not retain this")
    with pytest.raises(OSError):
        empty_store.forget("Existing")

    assert [record.title for record in empty_store.recall("")] == ["Existing"]
    reloaded = MemoryStore(str(empty_store._memories_file))
    assert [record.title for record in reloaded.recall("")] == ["Existing"]
    assert not list(empty_store._memories_file.parent.glob("*.tmp"))
