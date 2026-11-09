import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from ipsolver.l1_connection_shell.provider import Message, MessageRole
from ipsolver.l3_loops import repl
from ipsolver.l4_memory import conversation_memory
from ipsolver.l4_memory.conversation_memory import (
    _get_conversation_title,  # type: ignore
    load_conversation_context,
    save_buffer,
)
from ipsolver.l4_memory.memory_store import DuplicateEntryError, MemoryStore

FAKE_TITLE = "Test title"


@pytest.fixture
def empty_store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(str(tmp_path / "test_memory.json"))


@pytest.fixture(autouse=True)
def fake_title(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Keep every test offline: title generation never reaches the LLM."""
    mock = Mock(return_value=FAKE_TITLE)
    monkeypatch.setattr(conversation_memory, "_get_conversation_title", mock)
    return mock


# --------------------------------------------------------------------------
# save_buffer
# --------------------------------------------------------------------------


def test_save_buffer_saves_messages(empty_store: MemoryStore):
    history = [
        Message(role=MessageRole.USER, content="Howdy"),
        Message(role=MessageRole.HARNESS, content="Hello sir"),
    ]

    save_buffer(empty_store, "session-1", history)

    records = empty_store.recall("conversation:")
    assert len(records) == 1
    assert json.loads(records[0].fact) == [
        {"role": MessageRole.USER.value, "content": "Howdy"},
        {"role": str(MessageRole.HARNESS.value), "content": "Hello sir"},
    ]


def test_save_buffer_title_contains_generated_title_and_session(
    empty_store: MemoryStore,
):
    save_buffer(
        empty_store, "session-1", [Message(role=MessageRole.USER, content="Howdy")]
    )

    records = empty_store.recall("conversation:")
    assert records[0].title.startswith(f"conversation:{FAKE_TITLE}:session-1")


def test_save_buffer_generates_title_from_first_message(
    empty_store: MemoryStore, fake_title: Mock
):
    history = [
        Message(role=MessageRole.USER, content="First"),
        Message(role=MessageRole.HARNESS, content="Second"),
    ]

    save_buffer(empty_store, "session-1", history)

    fake_title.assert_called_once_with("First", empty_store)


def test_save_buffer_ignores_empty_history(empty_store: MemoryStore, fake_title: Mock):
    save_buffer(empty_store, "session-1", [])

    assert empty_store.recall("") == []
    fake_title.assert_not_called()


def test_save_buffer_creates_unique_entries_when_titles_differ(
    empty_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
):
    # Run the real title function; only the LLM call is mocked.
    monkeypatch.setattr(
        conversation_memory, "_get_conversation_title", _get_conversation_title
    )
    _patch_completion(monkeypatch, "Title A", "Title B")
    history = [Message(role=MessageRole.USER, content="Good morning!")]

    save_buffer(empty_store, "session-1", history)
    save_buffer(empty_store, "session-1", history)

    records = empty_store.recall("conversation:")
    assert len(records) == 2
    assert records[0].title != records[1].title


@pytest.mark.xfail(
    raises=DuplicateEntryError,
    strict=True,
    reason="Uniqueness relies on the LLM obeying the prompt; a repeated title "
    "makes the store reject the save and the conversation is lost.",
)
def test_save_buffer_survives_model_repeating_a_title(
    empty_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        conversation_memory, "_get_conversation_title", _get_conversation_title
    )
    _patch_completion(monkeypatch, "Same Title", "Same Title")
    history = [Message(role=MessageRole.USER, content="Good morning!")]

    save_buffer(empty_store, "session-1", history)
    save_buffer(empty_store, "session-1", history)

    assert len(empty_store.recall("conversation:")) == 2


def test_save_buffer_preserves_unicode(empty_store: MemoryStore):
    history = [Message(role=MessageRole.USER, content="Olá, André!")]

    save_buffer(empty_store, "session-1", history)

    record = empty_store.recall("conversation:")[0]
    assert "André" in record.fact  # stored unescaped, not as \u00e9
    assert json.loads(record.fact)[0]["content"] == "Olá, André!"


def test_save_buffer_preserves_history(empty_store: MemoryStore):
    history = [
        Message(role=MessageRole.USER, content="Hello!"),
        Message(role=MessageRole.HARNESS, content="Hi!"),
    ]
    snapshot = [(m.role, m.content) for m in history]

    save_buffer(empty_store, "session-1", history)

    assert [(m.role, m.content) for m in history] == snapshot


# --------------------------------------------------------------------------
# _get_conversation_title
# --------------------------------------------------------------------------


def _patch_completion(monkeypatch: pytest.MonkeyPatch, *contents: str | None) -> Mock:
    """Mock litellm.completion; each call returns the next content in order."""

    def make_response(content: str | None) -> Mock:
        response = Mock()
        response.choices = [Mock()]
        response.choices[0].message.content = content
        return response

    mock = Mock(side_effect=[make_response(c) for c in contents])
    monkeypatch.setattr(conversation_memory, "completion", mock)
    return mock


# _get_conversation_title is imported at module top, so it is the real function
# even though the autouse fixture replaces the attribute on the module.


def test_get_title_strips_model_output(
    empty_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
):
    _patch_completion(monkeypatch, "  Greeting From User  \n")

    assert _get_conversation_title("Hi there", empty_store) == "Greeting From User"


def test_get_title_sends_first_message_to_model(
    empty_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
):
    mock = _patch_completion(monkeypatch, "Some Title")

    _get_conversation_title("What is Rust?", empty_store)

    messages = mock.call_args.kwargs["messages"]
    assert messages[0]["role"] == "system"
    assert messages[-1] == {"role": "user", "content": "What is Rust?"}


def test_get_title_tells_model_which_titles_are_taken(
    empty_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
):
    empty_store.remember("conversation:Taken title:old-session", "[]")
    mock = _patch_completion(monkeypatch, "Fresh Title")

    _get_conversation_title("Hello", empty_store)

    system_prompt = mock.call_args.kwargs["messages"][0]["content"]
    assert "Taken title" in system_prompt


# --------------------------------------------------------------------------
# load_conversation_context
# --------------------------------------------------------------------------


def test_load_context_returns_saved_titles(empty_store: MemoryStore, fake_title: Mock):
    fake_title.side_effect = ["Old chat", "New chat"]
    save_buffer(empty_store, "old", [Message(MessageRole.USER, "Old conversation")])
    save_buffer(empty_store, "new", [Message(MessageRole.USER, "Recent conversation")])

    context = load_conversation_context(empty_store)

    assert isinstance(context, list)
    assert len(context) == 2
    assert any("Old chat" in title for title in context)
    assert any("New chat" in title for title in context)


def test_load_context_returns_titles_only_not_content(empty_store: MemoryStore):
    save_buffer(empty_store, "s1", [Message(MessageRole.USER, "My name is André")])

    context = load_conversation_context(empty_store)

    assert context
    assert all("My name is André" not in title for title in context)


def test_load_context_empty_store(empty_store: MemoryStore):
    assert load_conversation_context(empty_store) == []


# --------------------------------------------------------------------------
# REPL integration
# --------------------------------------------------------------------------


def test_repl_loads_titles_without_saving_them_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data" / "memory.json"
    store = MemoryStore(str(path))
    save_buffer(store, "previous", [Message(MessageRole.USER, "My name is André")])

    inputs = iter(["What is my name?", "exit"])
    monkeypatch.setattr("builtins.input", lambda *_: next(inputs))  # type: ignore
    agent = Mock()

    def respond(line: str, history: list[Message]) -> Message:
        assert history[0].role == MessageRole.SYSTEM
        assert FAKE_TITLE in history[0].content  # the title is surfaced...
        assert "My name is André" not in history[0].content  # ...the content isn't
        return Message(MessageRole.HARNESS, "I don't know yet")

    agent.run.side_effect = respond
    repl.run_repl(agent)

    records = MemoryStore(str(path)).recall("conversation:")
    assert len(records) == 2
    new_record = next(r for r in records if ":previous" not in r.title)
    transcript = json.loads(new_record.fact)
    assert transcript[0] == {"role": "user", "content": "What is my name?"}
    assert "My name is André" not in new_record.fact

    # Exiting without a new turn must not create a copy of the loaded history.
    monkeypatch.setattr("builtins.input", lambda *_: "exit")  # type: ignore
    repl.run_repl(agent)
    assert len(MemoryStore(str(path)).recall("conversation:")) == 2
