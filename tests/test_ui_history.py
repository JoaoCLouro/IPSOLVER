import asyncio
import json
from unittest.mock import Mock

from textual.widgets import Button

from ipsolver.l3_loops import repl
from ipsolver.l4_memory.memory_store import MemoryStore
from ipsolver.ui.cli import IPSolver


def make_history_app(tmp_path, monkeypatch):
    monkeypatch.setattr(IPSolver, "init_backend", Mock())
    monkeypatch.setattr(IPSolver, "check_connections", Mock())
    path = tmp_path / "memory.json"
    store = MemoryStore(str(path))
    transcript = json.dumps([{"role": "user", "content": "Hello"}])
    store.remember("Chat", transcript, session_id="one")
    store.remember("Chat extended", transcript, session_id="two")
    store.remember("Fact", "Keep this ordinary fact")
    app = IPSolver()
    app.session = repl.ConversationSession(
        Mock(default_prompt="Test assistant"), str(path)
    )
    monkeypatch.setattr(app, "notify", Mock())
    monkeypatch.setattr(app, "load_past_session", Mock())
    return app, path


def test_delete_button_removes_exact_record_and_refreshes_drawer(tmp_path, monkeypatch):
    app, path = make_history_app(tmp_path, monkeypatch)

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await app.action_toggle_history()
            await pilot.pause()
            button_id = next(
                key
                for key, title in app._history_delete_titles.items()
                if title == "Chat"
            )
            button = app.query_one(f"#{button_id}", Button)
            assert button.region.width == 8
            await pilot.click(f"#{button_id}")
            await pilot.pause()

            titles = {record.title for record in MemoryStore(str(path)).recall("")}
            assert titles == {"Chat extended", "Fact"}
            assert list(app._history_titles.values()) == ["Chat extended"]
            assert len(app.query(".history_row")) == 1
            assert app.query_one("#history_drawer").has_class("visible")
            app.load_past_session.assert_not_called()
            app.notify.assert_called_with("Conversation deleted.")
            # Refreshing a second time must not duplicate rows or button IDs.
            await app.populate_history_drawer()
            assert len(app.query(".history_row")) == 1
            await pilot.pause()
            remaining_id = next(iter(app._history_titles))
            await pilot.click(f"#{remaining_id}")
            await pilot.pause()
            app.load_past_session.assert_called_once_with("Chat extended")

    asyncio.run(scenario())


def test_delete_failure_keeps_history_visible(tmp_path, monkeypatch):
    app, path = make_history_app(tmp_path, monkeypatch)
    original = path.read_bytes()
    monkeypatch.setattr(
        app.session.store, "forget", Mock(side_effect=OSError("Read-only file"))
    )

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await app.action_toggle_history()
            await pilot.pause()
            await pilot.click(f"#{next(iter(app._history_delete_titles))}")
            await pilot.pause()
            assert len(app.query(".history_row")) == 2
            assert path.read_bytes() == original
            app.notify.assert_called_with(
                "Could not delete conversation: Read-only file", severity="error"
            )

    asyncio.run(scenario())


def test_missing_record_refreshes_stale_history(tmp_path, monkeypatch):
    app, _ = make_history_app(tmp_path, monkeypatch)

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await app.action_toggle_history()
            await pilot.pause()
            button_id = next(
                key
                for key, title in app._history_delete_titles.items()
                if title == "Chat"
            )
            app.session.store.forget("Chat")
            await pilot.click(f"#{button_id}")
            await pilot.pause()
            assert len(app.query(".history_row")) == 1
            app.notify.assert_called_with(
                "Conversation no longer exists.", severity="warning"
            )

    asyncio.run(scenario())
