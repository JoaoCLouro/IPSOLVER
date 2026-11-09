import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ipsolver.l4_memory.memory_store import (
    DuplicateEntryError,
    MemoryFact,
    MemoryRecord,
    MemoryStore,
)

NOW = datetime(2026, 11, 9, 12, 0, tzinfo=UTC)
MESSAGES = [
    {"role": "user", "content": "Olá, André!"},
    {"role": "assistant", "content": "Hello!"},
]


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "test_memory.json"


@pytest.fixture
def empty_store(path: Path) -> MemoryStore:
    return MemoryStore(str(path))


def remember(
    store: MemoryStore,
    title: str = "project",
    session_id: str = "1",
    messages: list[dict[str, str]] | None = None,
) -> MemoryRecord:
    return store.remember(
        title, session_id, NOW, MESSAGES if messages is None else messages
    )


# --------------------------------------------------------------------------
# remember
# --------------------------------------------------------------------------


def test_remember_returns_complete_record(empty_store: MemoryStore):
    record = remember(empty_store, "project", session_id="7")

    assert isinstance(record, MemoryRecord)
    assert record.title == "project"
    assert record.session_id == "7"
    assert record.messages == MESSAGES


def test_remember_uses_the_given_time(empty_store: MemoryStore):
    record = remember(empty_store)

    assert record.started_at == NOW
    assert record.last_updated_at == NOW


def test_remember_assigns_distinct_ids(empty_store: MemoryStore):
    first = remember(empty_store, "one")
    second = remember(empty_store, "two")
    third = remember(empty_store, "three")

    assert len({first.id, second.id, third.id}) == 3


def test_remember_prevents_duplicate_titles(empty_store: MemoryStore):
    remember(empty_store, "project", messages=[{"role": "user", "content": "first"}])

    with pytest.raises(DuplicateEntryError):
        remember(
            empty_store, "project", messages=[{"role": "user", "content": "second"}]
        )

    # The original must not have been overwritten.
    records = empty_store.recall("project")
    assert len(records) == 1
    assert records[0].messages == [{"role": "user", "content": "first"}]


def test_remember_prevents_duplicate_titles_across_instances(
    empty_store: MemoryStore, path: Path
):
    remember(empty_store, "project")

    reloaded = MemoryStore(str(path))

    with pytest.raises(DuplicateEntryError):
        remember(reloaded, "project")


def test_remember_keeps_file_valid_json_after_several_saves(
    empty_store: MemoryStore, path: Path
):
    for title in ("one", "two", "three"):
        remember(empty_store, title)

    json.loads(path.read_text(encoding="utf-8"))  # raises if the file is corrupt


def test_remember_creates_missing_parent_directories(tmp_path: Path):
    nested = tmp_path / "a" / "b" / "memory.json"

    remember(MemoryStore(str(nested)))

    assert nested.exists()


# --------------------------------------------------------------------------
# get_full_memory_context
# --------------------------------------------------------------------------


def test_context_empty_store(empty_store: MemoryStore):
    assert empty_store.get_full_memory_context() == {}


def test_context_maps_title_to_compact_fact(empty_store: MemoryStore):
    record = remember(empty_store, "project", session_id="3")

    context = empty_store.get_full_memory_context()

    assert context == {
        "project": MemoryFact(
            id=record.id, title="project", conversation_id="3", created_at=NOW
        )
    }


def test_context_facts_do_not_carry_messages(empty_store: MemoryStore):
    remember(empty_store)

    fact = empty_store.get_full_memory_context()["project"]

    assert not hasattr(fact, "messages")


def test_context_includes_memories_from_previous_sessions(
    empty_store: MemoryStore, path: Path
):
    record = remember(empty_store, "project", session_id="3")

    reloaded = MemoryStore(str(path))

    assert reloaded.get_full_memory_context() == {
        "project": MemoryFact(
            id=record.id, title="project", conversation_id="3", created_at=NOW
        )
    }


# --------------------------------------------------------------------------
# recall
# --------------------------------------------------------------------------


def test_recall_matches_title_substring_case_insensitively(empty_store: MemoryStore):
    remember(empty_store, "User name")
    remember(empty_store, "Project stack")
    remember(empty_store, "User hobby")

    results = empty_store.recall("USER")

    assert sorted(record.title for record in results) == ["User hobby", "User name"]


def test_recall_returns_full_records(empty_store: MemoryStore):
    saved = remember(empty_store, "project", session_id="5")

    (record,) = empty_store.recall("project")

    assert isinstance(record, MemoryRecord)
    assert record.id == saved.id
    assert record.session_id == "5"
    assert record.messages == MESSAGES


def test_recall_returns_empty_list_for_no_matches(empty_store: MemoryStore):
    remember(empty_store, "project")

    assert empty_store.recall("java") == []


def test_recall_on_store_that_never_saved_anything(empty_store: MemoryStore):
    assert empty_store.recall("anything") == []


def test_recall_works_after_reload_and_preserves_unicode(
    empty_store: MemoryStore, path: Path
):
    remember(empty_store, "project")

    (record,) = MemoryStore(str(path)).recall("project")

    assert record.messages == MESSAGES
    assert record.started_at == NOW


# --------------------------------------------------------------------------
# forget
# --------------------------------------------------------------------------


def test_forget_removes_existing_title(empty_store: MemoryStore):
    remember(empty_store, "project")

    assert empty_store.forget("project") is True

    assert empty_store.recall("project") == []
    assert "project" not in empty_store.get_full_memory_context()


def test_forget_persists_across_instances(empty_store: MemoryStore, path: Path):
    remember(empty_store, "project")
    empty_store.forget("project")

    assert "project" not in MemoryStore(str(path)).get_full_memory_context()


def test_forget_returns_false_for_missing_title_and_keeps_others(
    empty_store: MemoryStore,
):
    remember(empty_store, "project")

    assert empty_store.forget("non_existent") is False
    assert "project" in empty_store.get_full_memory_context()


def test_forget_on_store_that_never_saved_anything(empty_store: MemoryStore):
    assert empty_store.forget("anything") is False


def test_title_can_be_reused_after_forget(empty_store: MemoryStore):
    remember(empty_store, "project")
    empty_store.forget("project")

    remember(empty_store, "project")  # must not raise DuplicateEntryError

    assert len(empty_store.recall("project")) == 1


# --------------------------------------------------------------------------
# robustness
# --------------------------------------------------------------------------


def test_corrupted_file_starts_an_empty_store(path: Path):
    path.write_text("this is not json", encoding="utf-8")

    store = MemoryStore(str(path))

    assert store.get_full_memory_context() == {}


def test_corrupted_file_is_kept_as_a_backup_not_overwritten(path: Path):
    path.write_text("this is not json", encoding="utf-8")

    store = MemoryStore(str(path))
    remember(store, "project")  # a later save must not destroy the old data

    backup = path.with_name(path.name + ".corrupt")
    assert backup.read_text(encoding="utf-8") == "this is not json"


def test_session_ids_stay_strings_after_a_reload(empty_store: MemoryStore, path: Path):
    remember(empty_store, "numeric-looking", session_id="7")
    remember(empty_store, "uuid-like", session_id="3f9a-c1d2")

    context = MemoryStore(str(path)).get_full_memory_context()

    # "7" must not come back as the int 7.
    assert context["numeric-looking"].conversation_id == "7"
    assert context["uuid-like"].conversation_id == "3f9a-c1d2"
