import json
from itertools import count
from pathlib import Path
from unittest.mock import Mock

import nltk  # type: ignore[import-untyped]
import pytest

from ipsolver.l1_connection_shell.provider import Message, MessageRole
from ipsolver.l4_memory.conversation_memory import _get_conversation_title, save_buffer  # type: ignore
from ipsolver.l4_memory.memory_store import MemoryStore


@pytest.fixture(scope="session", autouse=True)
def download_nltk_data():
    nltk.download("punkt_tab", quiet=True)  # pyright: ignore[reportUnknownMemberType]


@pytest.fixture(autouse=True)
def generated_titles(monkeypatch: pytest.MonkeyPatch) -> None:
    titles = count(1)

    def generate_title(*_: object) -> str:
        return f"Generated title {next(titles)}"

    monkeypatch.setattr(
        "ipsolver.l4_memory.conversation_memory._get_conversation_title",
        generate_title,
    )


@pytest.fixture
def empty_store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(str(tmp_path / "test_memory.json"))


def test_save_buffer_saves_messages(empty_store: MemoryStore):
    history = [
        Message(role=MessageRole.USER, content="Howdy"),
        Message(role=MessageRole.HARNESS, content="Hello sir"),
    ]

    save_buffer(empty_store, "session-1", history)

    records = empty_store.recall("")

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

    records = empty_store.recall("")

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
    records = reloaded_store.recall("")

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


def test_load_context_uses_recent_conversations_within_budget(empty_store: MemoryStore):
    from ipsolver.l4_memory.conversation_memory import load_conversation_context

    empty_store.remember("preference", "Do not include this unrelated fact")
    save_buffer(empty_store, "old", [Message(MessageRole.USER, "Old conversation")])
    save_buffer(empty_store, "new", [Message(MessageRole.USER, "Recent conversation")])

    context = load_conversation_context(empty_store)

    assert context.index("Recent conversation") < context.index("Old conversation")
    assert "unrelated fact" not in context
    assert len(load_conversation_context(empty_store, max_chars=80)) <= 80
    assert load_conversation_context(empty_store, max_chars=0) == ""


def test_load_context_skips_invalid_transcripts(empty_store: MemoryStore):
    from ipsolver.l4_memory.conversation_memory import load_conversation_context

    for index, fact in enumerate(["not json", "{}", "[]", '[{"role": "user"}]']):
        empty_store.remember(
            f"Invalid transcript {index}", fact, session_id="invalid-session"
        )

    assert load_conversation_context(empty_store) == ""


def test_repl_loads_context_without_saving_it_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):

    from ipsolver.l3_loops import repl

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data" / "memory.json"
    store = MemoryStore(str(path))
    save_buffer(store, "previous", [Message(MessageRole.USER, "My name is André")])
    inputs = iter(["What is my name?", "exit"])
    monkeypatch.setattr("builtins.input", lambda *args: next(inputs))  # type: ignore
    agent = Mock()

    def respond(line: str, history: list[Message]) -> Message:
        # history[0] is always a default system message, so the first user message is at index 1
        assert history[1].role == MessageRole.SYSTEM
        assert "My name is André" in history[1].content
        return Message(MessageRole.HARNESS, "André")

    agent.run.side_effect = respond
    repl.run_repl(agent)

    records = MemoryStore(str(path)).recall("")
    assert len(records) == 2
    new_record = next(record for record in records if record.session_id != "previous")
    transcript = json.loads(new_record.fact)
    assert transcript[0] == {"role": "user", "content": "What is my name?"}
    assert "My name is André" not in new_record.fact

    # Exiting without a new turn must not create a copy of the loaded history.
    monkeypatch.setattr("builtins.input", lambda *args: "exit")  # type: ignore
    repl.run_repl(agent)
    assert len(MemoryStore(str(path)).recall("")) == 2


def test_generated_title_is_the_persisted_dictionary_key(
    empty_store: MemoryStore, tmp_path: Path
):
    save_buffer(empty_store, "session-1", [Message(MessageRole.USER, "Hello")])

    data = json.loads((tmp_path / "test_memory.json").read_text())
    assert list(data) == ["Generated title 1"]
    assert data["Generated title 1"]["session_id"] == "session-1"


def test_title_generation_preserves_model_and_prompt(empty_store: MemoryStore):

    empty_store.remember("Existing title", "Some fact")

    prompt = "  This is a short conversation prompt.  "
    generated_title = _get_conversation_title(prompt, empty_store)

    assert generated_title.startswith("This is a short conversation prompt.")
    assert generated_title.split("_")[-1].isdigit()
