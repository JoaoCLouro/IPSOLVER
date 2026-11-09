from datetime import UTC, datetime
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
from ipsolver.l4_memory.memory_store import (
    DuplicateEntryError,
    MemoryFact,
    MemoryStore,
)

FAKE_TITLE = "Test title"
NOW = datetime(2026, 11, 9, 12, 0, tzinfo=UTC)


@pytest.fixture
def empty_store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(str(tmp_path / "test_memory.json"))


@pytest.fixture(autouse=True)
def fake_title(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Keep every test offline: title generation never reaches the LLM."""
    mock = Mock(return_value=FAKE_TITLE)
    monkeypatch.setattr(conversation_memory, "_get_conversation_title", mock)
    return mock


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


def _use_real_title_function(monkeypatch: pytest.MonkeyPatch) -> None:
    # `_get_conversation_title` is imported at module top, so it is the real
    # function even though the autouse fixture replaced the module attribute.
    monkeypatch.setattr(
        conversation_memory, "_get_conversation_title", _get_conversation_title
    )


# --------------------------------------------------------------------------
# save_buffer
# --------------------------------------------------------------------------


def test_save_buffer_saves_messages(empty_store: MemoryStore):
    history = [
        Message(role=MessageRole.USER, content="Howdy"),
        Message(role=MessageRole.HARNESS, content="Hello sir"),
    ]

    save_buffer(empty_store, "1", history, NOW)

    (record,) = empty_store.recall(FAKE_TITLE)
    assert record.messages == [
        {"role": str(MessageRole.USER.value), "content": "Howdy"},
        {"role": str(MessageRole.HARNESS.value), "content": "Hello sir"},
    ]


def test_save_buffer_stores_generated_title_session_and_time(
    empty_store: MemoryStore,
):
    save_buffer(empty_store, "42", [Message(MessageRole.USER, "Howdy")], NOW)

    (record,) = empty_store.recall(FAKE_TITLE)
    assert record.title == FAKE_TITLE
    assert record.session_id == "42"
    assert record.started_at == NOW


def test_save_buffer_generates_title_from_first_message(
    empty_store: MemoryStore, fake_title: Mock
):
    history = [
        Message(role=MessageRole.USER, content="First"),
        Message(role=MessageRole.HARNESS, content="Second"),
    ]

    save_buffer(empty_store, "1", history, NOW)

    fake_title.assert_called_once_with("First", empty_store)


def test_save_buffer_ignores_empty_history(empty_store: MemoryStore, fake_title: Mock):
    save_buffer(empty_store, "1", [], NOW)

    assert empty_store.get_full_memory_context() == {}
    fake_title.assert_not_called()


def test_save_buffer_creates_unique_entries_when_titles_differ(
    empty_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
):
    _use_real_title_function(monkeypatch)
    _patch_completion(monkeypatch, "Title A", "Title B")
    history = [Message(role=MessageRole.USER, content="Good morning!")]

    save_buffer(empty_store, "1", history, NOW)
    save_buffer(empty_store, "1", history, NOW)

    assert set(empty_store.get_full_memory_context()) == {"Title A", "Title B"}


@pytest.mark.xfail(
    raises=DuplicateEntryError,
    strict=True,
    reason="Uniqueness relies on the LLM obeying the prompt; a repeated title "
    "makes the store reject the save and the conversation is lost.",
)
def test_save_buffer_survives_model_repeating_a_title(
    empty_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
):
    _use_real_title_function(monkeypatch)
    _patch_completion(monkeypatch, "Same Title", "Same Title")
    history = [Message(role=MessageRole.USER, content="Good morning!")]

    save_buffer(empty_store, "1", history, NOW)
    save_buffer(empty_store, "1", history, NOW)

    assert len(empty_store.get_full_memory_context()) == 2


def test_save_buffer_preserves_unicode(empty_store: MemoryStore):
    save_buffer(empty_store, "1", [Message(MessageRole.USER, "Olá, André!")], NOW)

    (record,) = empty_store.recall(FAKE_TITLE)
    assert record.messages[0]["content"] == "Olá, André!"


def test_save_buffer_preserves_history(empty_store: MemoryStore):
    history = [
        Message(role=MessageRole.USER, content="Hello!"),
        Message(role=MessageRole.HARNESS, content="Hi!"),
    ]
    snapshot = [(m.role, m.content) for m in history]

    save_buffer(empty_store, "1", history, NOW)

    assert [(m.role, m.content) for m in history] == snapshot


# --------------------------------------------------------------------------
# _get_conversation_title
# --------------------------------------------------------------------------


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
    empty_store.remember("Taken title", "1", NOW, [])
    mock = _patch_completion(monkeypatch, "Fresh Title")

    _get_conversation_title("Hello", empty_store)

    system_prompt = mock.call_args.kwargs["messages"][0]["content"]
    assert "Taken title" in system_prompt


# --------------------------------------------------------------------------
# load_conversation_context
# --------------------------------------------------------------------------


def test_load_context_returns_facts_keyed_by_title(
    empty_store: MemoryStore, fake_title: Mock
):
    fake_title.side_effect = ["Old chat", "New chat"]
    save_buffer(empty_store, "1", [Message(MessageRole.USER, "Old conversation")], NOW)
    save_buffer(
        empty_store, "2", [Message(MessageRole.USER, "Recent conversation")], NOW
    )

    context = load_conversation_context(empty_store)

    assert set(context) == {"Old chat", "New chat"}
    assert all(isinstance(fact, MemoryFact) for fact in context.values())
    assert context["Old chat"].conversation_id == "1"
    assert context["New chat"].conversation_id == "2"


def test_load_context_returns_no_message_content(empty_store: MemoryStore):
    save_buffer(empty_store, "1", [Message(MessageRole.USER, "My name is André")], NOW)

    context = load_conversation_context(empty_store)

    assert context
    assert "My name is André" not in str(context)


def test_load_context_empty_store(empty_store: MemoryStore):
    assert load_conversation_context(empty_store) == {}


# --------------------------------------------------------------------------
# REPL integration (not verified: depends on repl.py, which I haven't seen)
# --------------------------------------------------------------------------


def test_repl_loads_titles_without_saving_them_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_title: Mock
):
    fake_title.side_effect = ["Previous chat", "New chat"]
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data" / "memory.json"
    store = MemoryStore(str(path))
    save_buffer(store, "1", [Message(MessageRole.USER, "My name is André")], NOW)

    inputs = iter(["What is my name?", "exit"])
    monkeypatch.setattr("builtins.input", lambda *_: next(inputs))  # type: ignore
    agent = Mock()

    def respond(line: str, history: list[Message]) -> Message:
        assert history[0].role == MessageRole.SYSTEM
        assert "Previous chat" in history[0].content  # the title is surfaced...
        assert "My name is André" not in history[0].content  # ...the content isn't
        return Message(MessageRole.HARNESS, "I don't know yet")

    agent.run.side_effect = respond
    repl.run_repl(agent)

    reloaded = MemoryStore(str(path))
    print(sorted(p.name for p in path.parent.iterdir()))
    print(path.read_text() if path.exists() else "no file")
    assert set(reloaded.get_full_memory_context()) == {"Previous chat", "New chat"}
    (new_record,) = reloaded.recall("New chat")
    assert new_record.messages[0] == {"role": "user", "content": "What is my name?"}
    assert "My name is André" not in str(new_record.messages)

    # Exiting without a new turn must not create a copy of the loaded history.
    monkeypatch.setattr("builtins.input", lambda *_: "exit")  # type: ignore
    repl.run_repl(agent)
    assert len(MemoryStore(str(path)).get_full_memory_context()) == 2
