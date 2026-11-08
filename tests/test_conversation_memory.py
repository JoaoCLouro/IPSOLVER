import json
from pathlib import Path

import pytest

from ipsolver.l1_connection_shell.provider import Message, MessageRole
from ipsolver.l4_memory.conversation_memory import save_buffer
from ipsolver.l4_memory.memory_store import MemoryStore


@pytest.fixture
def empty_store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(str(tmp_path / "test_memory.json"))


def test_save_buffer_saves_messages(empty_store: MemoryStore):
    history = [
        Message(role=MessageRole.USER, content="Howdy"),
        Message(role=MessageRole.HARNESS, content="Hello sir"),
    ]

    save_buffer(empty_store, "session-1", history)

    records = empty_store.recall("conversation:session-1:")

    assert len(records) == 1
    assert json.loads(records[0].fact) == [
        {"role": MessageRole.USER.value, "content": "Howdy"},
        {"role": MessageRole.HARNESS.value, "content": "Hello sir"},
    ]


def test_save_buffer_ignores_empty_history(empty_store: MemoryStore):
    save_buffer(empty_store, "session-1", [])

    assert empty_store.recall("") == []


def test_save_buffer_creates_unique_entries(empty_store: MemoryStore):
    history = [
        Message(role=MessageRole.USER, content="Good morning!"),
    ]

    save_buffer(empty_store, "session-1", history)
    save_buffer(empty_store, "session-1", history)

    records = empty_store.recall("conversation:session-1:")

    assert len(records) == 2
    assert records[0].title != records[1].title


def test_save_buffer_persists_across_instances(
    empty_store: MemoryStore, tmp_path: Path
):
    history = [
        Message(role=MessageRole.USER, content="Olá, André!"),
        Message(role=MessageRole.HARNESS, content="Hello!"),
    ]

    save_buffer(empty_store, "session-1", history)

    reloaded_store = MemoryStore(str(tmp_path / "test_memory.json"))
    records = reloaded_store.recall("conversation:session-1:")

    assert len(records) == 1
    assert json.loads(records[0].fact) == [
        {"role": MessageRole.USER.value, "content": "Olá, André!"},
        {"role": MessageRole.HARNESS.value, "content": "Hello!"},
    ]


def test_save_buffer_preserves_history(empty_store: MemoryStore):
    history = [
        Message(role=MessageRole.USER, content="Hello!"),
        Message(role=MessageRole.HARNESS, content="Hi!"),
    ]
    original_messages = history.copy()
    original_contents = [(message.role, message.content) for message in history]

    save_buffer(empty_store, "session-1", history)

    assert history == original_messages
    assert [(message.role, message.content) for message in history] == original_contents
