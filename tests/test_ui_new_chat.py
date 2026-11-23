import asyncio
import json
from threading import Event
from unittest.mock import Mock

from textual.widgets import Button, Input, RichLog

from ipsolver.l1_connection_shell.provider import Message, MessageRole
from ipsolver.l3_loops import repl
from ipsolver.l4_memory import conversation_memory
from ipsolver.ui.cli import IPSolver


def test_stop_blocks_resubmission_until_query_finishes(tmp_path, monkeypatch):
    entered, release = Event(), Event()

    def respond(query, history):
        if query == "first":
            entered.set()
            assert release.wait(5)
        else:
            assert [message.content for message in history[1:]] == ["first"]
        return Message(MessageRole.HARNESS, f"Reply to {query}")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(IPSolver, "check_connections", Mock())
    monkeypatch.setattr(IPSolver, "init_backend", Mock())
    monkeypatch.setattr(
        conversation_memory, "_get_conversation_title", Mock(return_value="Saved chat")
    )
    agent = Mock(default_prompt="Test assistant")
    agent.run.side_effect = respond
    app = IPSolver()
    app.session = repl.ConversationSession(agent)
    original_id = app.session.session_id

    async def scenario():
        async with app.run_test(size=(80, 24)) as pilot:
            chat_input = app.query_one("#chat_input", Input)
            new_chat = app.query_one("#new_chat_btn", Button)
            assert new_chat.disabled
            app._enable_input()

            await app.on_input_submitted(Input.Submitted(chat_input, "first"))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                await pilot.pause()
                await pilot.click("#stop_btn")
                await pilot.pause()
                assert app._stop_requested
                assert chat_input.disabled and new_chat.disabled
                await app.on_input_submitted(Input.Submitted(chat_input, "blocked"))
                agent.run.assert_called_once()
            finally:
                release.set()

            await app.workers.wait_for_complete()
            assert not chat_input.disabled and not new_chat.disabled
            assert chat_input.has_focus
            await pilot.press("s", "e", "c", "o", "n", "d", "enter")
            await app.workers.wait_for_complete()
            assert agent.run.call_count == 2

            await pilot.click("#new_chat_btn")
            await pilot.pause()
            assert app.session.session_id != original_id
            assert chat_input.has_focus
            assert not app.query_one(RichLog).lines
            assert list(app._history_titles.values()) == ["Saved chat"]
            record = app.session.store.recall("Saved chat")[0]
            assert [message["content"] for message in json.loads(record.fact)] == [
                "first",
                "second",
                "Reply to second",
            ]

            first_new_id = app.session.session_id
            await pilot.click("#new_chat_btn")
            await pilot.pause()
            assert app.session.session_id != first_new_id
            assert list(app._history_titles.values()) == ["Saved chat"]

    asyncio.run(scenario())
