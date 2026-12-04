import logging
import os
import socket
from datetime import datetime
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

import httpx
from rich.markup import escape
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.theme import Theme
from textual.widgets import Button, Footer, Input, RichLog, Static

from ipsolver.defaults import OLLAMA_LOCAL_URL, OPENROUTER_URL, SANDBOX_LOCAL_URL
from ipsolver.l1_connection_shell.provider import (
    Provider,
    ProviderType,
    QueryError,
    SandBox,
)
from ipsolver.l2_tools.implementations import registry
from ipsolver.l3_loops.agentloop import AgentLoop
from ipsolver.l3_loops.session import ConversationSession
from ipsolver.l4_memory.models import TRANSCRIPT_ADAPTER


def _parse_url(url: str, default_host: str, default_port: int) -> tuple[str, int]:
    try:
        parsed = urlparse(url)
        return parsed.hostname or default_host, parsed.port or default_port
    except ValueError, AttributeError:
        return default_host, default_port


OLLAMA_HOST = _parse_url(
    os.getenv("OLLAMA_LOCAL_URL", OLLAMA_LOCAL_URL), "localhost", 11434
)
SANDBOX_HOST = _parse_url(
    os.getenv("SANDBOX_LOCAL_URL", SANDBOX_LOCAL_URL), "localhost", 8080
)

# CUSTOM THEMES

THEME_SUBTITLES: dict[str, str] = {
    "ipsolver-dark": "Cyberpunk Neon",
    "ipsolver-light": "Daylight",
    "ipsolver-alien": "Alien",
    "ipsolver-redracing": "Red Bull Racing",
}

DARK_THEME = Theme(
    name="ipsolver-dark",
    primary="#00f5d4",
    secondary="#ff75b5",
    accent="#ff75b5",
    foreground="#00f5d4",
    background="#140b29",
    surface="#140b29",
    panel="#140b29",
    success="#00f5d4",
    warning="#ff75b5",
    error="#ff75b5",
    dark=True,
)

LIGHT_THEME = Theme(
    name="ipsolver-light",
    primary="#0369a1",
    secondary="#18181b",
    accent="#0369a1",
    foreground="#18181b",
    background="#f4f1ea",
    surface="#f4f1ea",
    panel="#f4f1ea",
    success="#0369a1",
    warning="#0369a1",
    error="#0369a1",
    dark=False,
)

ALIEN_THEME = Theme(
    name="ipsolver-alien",
    primary="#22c55e",
    secondary="#86efac",
    accent="#22c55e",
    foreground="#86efac",
    background="#071a0e",
    surface="#071a0e",
    panel="#071a0e",
    success="#22c55e",
    warning="#22c55e",
    error="#22c55e",
    dark=True,
)

RED_RACING_THEME = Theme(
    name="ipsolver-redracing",
    primary="#ef4444",
    secondary="#facc15",
    accent="#ef4444",
    foreground="#facc15",
    background="#0b1938",
    surface="#0b1938",
    panel="#0b1938",
    success="#facc15",
    warning="#facc15",
    error="#ef4444",
    dark=True,
)


class IPSolver(App):
    """A CLI UI for IPSolver made with textual"""

    CSS_PATH = "ipsolver.tcss"

    BINDINGS = [  # noqa: RUF012
        ("h", "toggle_history", "History"),
        ("c", "enable_chat", "Chat"),
        ("t", "switch_theme", "Theme Switch"),
        ("escape", "stop_action", "Stop / Unfocus"),
        ("q", "quit", "Quit"),
    ]

    THEME_ORDER = (
        "ipsolver-dark",
        "ipsolver-light",
        "ipsolver-alien",
        "ipsolver-redracing",
    )

    def __init__(self) -> None:
        super().__init__()
        self.provider: Provider | None = None
        self.sandbox: SandBox | None = None
        self.session: ConversationSession | None = None
        self._query_running = False
        self._stop_requested = False
        self._history_titles: dict[str, str] = {}
        self._history_delete_titles: dict[str, str] = {}

    @property
    def _cloud(self) -> bool:
        """True when the MODE env var selects the cloud (OpenRouter) backend."""
        return os.getenv("MODE", "local").lower() == "cloud"

    def compose(self) -> ComposeResult:
        with Horizontal(id="custom_header"):
            yield Static("IPSolver", id="header_title")
            yield Static(f"— {THEME_SUBTITLES['ipsolver-dark']}", id="header_subtitle")
            yield Static("", id="header_health")
            yield Static("", id="header_clock")

        with Horizontal():
            with Vertical(id="main_area"):
                yield RichLog(id="chat_log", wrap=True, markup=True)
                with Horizontal(id="input_area"):
                    yield Input(
                        id="chat_input", placeholder="Connecting to model & sandbox..."
                    )
                    yield Button("New Chat", id="new_chat_btn", disabled=True)
                    yield Button("STOP", id="stop_btn")

            with VerticalScroll(id="history_drawer"):
                yield Static("PREVIOUS CHATS", classes="drawer_title")

        yield Footer()

    def on_mount(self) -> None:
        for theme in (
            DARK_THEME,
            LIGHT_THEME,
            ALIEN_THEME,
            RED_RACING_THEME,
        ):
            self.register_theme(theme)
        self.theme = self.THEME_ORDER[0]

        self.query_one("#chat_log").border_title = " Chat "
        self.query_one("#history_drawer").border_title = " History "

        self._update_clock()
        self.set_interval(1, self._update_clock)

        self.check_connections()
        self.set_interval(10, self.check_connections)

        self.query_one("#chat_input").disabled = True
        self.init_backend()

    @work(thread=True)
    def init_backend(self) -> None:
        log = self.query_one(RichLog)
        v = self.get_css_variables()
        try:
            self.app.call_from_thread(
                log.write,
                f"[bold {v['primary']}]System:[/bold {v['primary']}] Initializing Provider and Sandbox...",
            )
            if self._cloud:
                self.provider = Provider(
                    ProviderType.OPENROUTER,
                    model=os.getenv(
                        "OPENROUTER_MODEL", "baidu/ernie-5.5-flash-preview:free"
                    ),
                )
            else:
                self.provider = Provider(model=os.getenv("OLLAMA_MODEL", "qwen3:1.7b"))
            self.sandbox = SandBox()
            agent_loop = AgentLoop(
                client=self.provider, sandbox=self.sandbox, registry=registry
            )
            self.session = ConversationSession(agent_loop)

            self.app.call_from_thread(
                log.write,
                f"[bold {v['primary']}]System:[/bold {v['primary']}] Connected. Welcome to IPSolver. Ready.",
            )
            self.app.call_from_thread(self._enable_input)
            self.app.call_from_thread(self._refresh_history)
        except QueryError as e:
            self.app.call_from_thread(
                log.write,
                f"[bold {v['error']}]System Error:[/bold {v['error']}] {e}",
            )
        except (RuntimeError, OSError) as e:
            self.app.call_from_thread(
                log.write,
                f"[bold {v['error']}]System Error:[/bold {v['error']}] Failed to initialize backend: {e}",
            )

    def _enable_input(self) -> None:
        inp = self.query_one("#chat_input", Input)
        inp.disabled = False
        inp.placeholder = "Press 'c' to type a message..."

        self.query_one("#new_chat_btn", Button).disabled = False

    def _refresh_history(self) -> None:
        self.call_later(self.populate_history_drawer)

    def on_unmount(self) -> None:
        if self.session:
            try:
                self.session.save()
            except OSError as e:
                logger.debug("Could not save session on unmount: %s", e)
        if self.provider:
            try:
                self.provider.destroy()
            except (OSError, RuntimeError) as e:
                logger.debug("Could not destroy provider on unmount: %s", e)
        if self.sandbox:
            try:
                self.sandbox.destroy()
            except (OSError, RuntimeError) as e:
                logger.debug("Could not destroy sandbox on unmount: %s", e)

    def _update_clock(self) -> None:
        for clock in self.query("#header_clock").results(Static):
            clock.update(datetime.now().strftime("%H:%M:%S"))

    @work(thread=True)
    def check_connections(self) -> None:
        llm_ok = (
            self._ping_openrouter() if self._cloud else self._ping_port(*OLLAMA_HOST)
        )
        sandbox_ok = self._ping_port(*SANDBOX_HOST)
        self.app.call_from_thread(self._render_health, llm_ok, sandbox_ok)

    @staticmethod
    def _ping_port(host: str, port: int, timeout: float = 0.5) -> bool:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    @staticmethod
    def _ping_openrouter(timeout: float = 2.0) -> bool:
        """GETs the same endpoint the provider POSTs to; anything below 500 means it answers."""
        url = f"{OPENROUTER_URL.rstrip('/')}/chat/completions"
        try:
            return httpx.get(url, timeout=timeout).status_code < 500
        except httpx.HTTPError:
            return False

    def _render_health(self, llm_ok: bool, sandbox_ok: bool) -> None:
        v = self.get_css_variables()

        def dot(ok: bool) -> str:
            color = v["success"] if ok else v["error"]
            return f"[bold {color}]●[/bold {color}]"

        label = "OpenRouter" if self._cloud else "Ollama"
        self.query_one("#header_health", Static).update(
            f"[{v['text-muted']}]Health[/]  {dot(llm_ok)} {label}  {dot(sandbox_ok)} Sandbox"
        )

    async def action_toggle_history(self) -> None:
        drawer = self.query_one("#history_drawer")
        if not drawer.has_class("visible"):
            await self.populate_history_drawer()
        drawer.toggle_class("visible")

    async def populate_history_drawer(self) -> None:
        drawer = self.query_one("#history_drawer", VerticalScroll)
        await drawer.remove_children(".history_row")
        self._history_titles.clear()
        self._history_delete_titles.clear()

        if not self.session:
            return

        try:
            records = sorted(
                (r for r in self.session.store.recall("") if r.session_id is not None),
                key=lambda r: r.created_at,
                reverse=True,
            )
        except (OSError, RuntimeError) as e:
            logger.debug("Could not load history drawer: %s", e)
            return

        rows = []
        for i, record in enumerate(records):
            btn_id = f"hist_{i}"  # unique, no hash collisions
            delete_id = f"hist_delete_{i}"
            self._history_titles[btn_id] = record.title
            self._history_delete_titles[delete_id] = record.title
            rows.append(
                Horizontal(
                    Button(record.title, classes="history_item", id=btn_id),
                    Button(
                        "Delete",
                        classes="history_delete",
                        id=delete_id,
                        variant="error",
                    ),
                    classes="history_row",
                )
            )
        if rows:
            await drawer.mount_all(rows)

    def action_enable_chat(self) -> None:
        self.query_one(Input).focus()

    def action_switch_theme(self) -> None:
        current_idx = self.THEME_ORDER.index(self.theme)
        self.theme = self.THEME_ORDER[(current_idx + 1) % len(self.THEME_ORDER)]
        label = THEME_SUBTITLES.get(self.theme, self.theme)
        self.query_one("#header_subtitle", Static).update(f"— {label}")
        self.check_connections()

    def action_stop_action(self) -> None:
        self.app.set_focus(None)
        if not self._query_running or self._stop_requested:
            return

        # The synchronous query can still update the session until it returns.
        self._stop_requested = True
        self.query_one("#stop_btn").remove_class("visible")
        self.query_one(RichLog).write(
            "System: Stop requested. Waiting for the current query to finish."
        )

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "stop_btn":
            self.action_stop_action()
        elif event.button.id in self._history_delete_titles:
            event.stop()
            await self.delete_past_session(self._history_delete_titles[event.button.id])
        elif event.button.id in self._history_titles:
            self.load_past_session(self._history_titles[event.button.id])
        elif event.button.id == "new_chat_btn":
            await self.start_new_chat()

    async def delete_past_session(self, title: str) -> None:
        """
        Delete an exact saved conversation title and refresh the history drawer.

        Args:
            title: Exact title of the saved record to remove.

        Returns:
            None. Notify the user of success, a missing record, or a write error.

        Note:
            This removes the persisted record only. Messages already displayed
            or loaded into the active session's context remain unchanged.
        """
        if not self.session:
            return

        try:
            deleted = self.session.store.forget(title)
        except OSError as exc:
            self.notify(f"Could not delete conversation: {exc}", severity="error")
            return

        await self.populate_history_drawer()

        if deleted:
            self.notify("Conversation deleted.")
        else:
            self.notify("Conversation no longer exists.", severity="warning")

    def load_past_session(self, title: str) -> None:
        if not self.session:
            return
        records = self.session.store.recall(title)
        if not records:
            return
        record = records[0]
        try:
            transcript = TRANSCRIPT_ADAPTER.validate_json(record.fact)
            log = self.query_one(RichLog)
            c = self.current_theme
            log.write(
                f"\n[bold {c.accent}]--- Loaded History: {escape(record.title)} ---[/bold {c.accent}]"
            )
            for msg in transcript:
                role_label = "You" if str(msg.role) in ("user", "1") else "Agent"
                color = c.secondary if role_label == "You" else c.primary
                log.write(
                    f"[bold {color}]{role_label}:[/bold {color}] {escape(msg.content)}"
                )
            log.write(
                f"[bold {c.accent}]------------------------------------[/bold {c.accent}]\n"
            )
            self.call_later(self.action_toggle_history)
        except (ValueError, TypeError, OSError) as e:
            logger.debug("Failed to parse transcript: %s", e)

    async def on_input_submitted(self, message: Input.Submitted) -> None:
        user_text = message.value.strip()
        if not user_text or not self.session or self._query_running:
            return

        self._query_running = True
        self.query_one("#new_chat_btn", Button).disabled = True

        v = self.get_css_variables()
        log = self.query_one(RichLog)
        log.write(
            f"[bold {v['secondary']}]You:[/bold {v['secondary']}] {escape(user_text)}"
        )
        message.control.value = ""

        self.query_one("#chat_input").disabled = True
        self.query_one("#stop_btn").add_class("visible")
        self.run_agent_query(user_text, len(self.session.history))

    @work(thread=True, exclusive=True)
    def run_agent_query(self, query: str, history_start: int) -> None:
        text = ""
        try:
            v = self.get_css_variables()
            log = self.query_one(RichLog)
            self.app.call_from_thread(
                log.write,
                f"[bold {v['accent']}]Agent:[/bold {v['accent']}] Thinking...",
            )
            assert self.session is not None
            text = self.session.submit(query).content
        except QueryError as e:
            text = f"Query error: {e}"
        except (OSError, RuntimeError, ValueError, AssertionError) as e:
            text = f"Error: {e}"
        finally:
            self.app.call_from_thread(self._finish_generation, text, history_start)

    def _finish_generation(self, text: str, history_start: int) -> None:
        if self._stop_requested and self.session is not None:
            # Keep the prompt shown in the UI and discard any reply from this turn.
            del self.session.history[history_start + 1 :]
        else:
            v = self.get_css_variables()
            self.query_one(RichLog).write(
                f"[bold {v['primary']}]Agent:[/bold {v['primary']}] {escape(text)}"
            )
        self._stop_requested = False
        self._query_running = False
        self.query_one("#stop_btn").remove_class("visible")
        input_widget = self.query_one("#chat_input")
        input_widget.disabled = False
        input_widget.focus()

        new_chat_widget = self.query_one("#new_chat_btn", Button)
        new_chat_widget.disabled = False

    async def start_new_chat(self) -> None:
        session = self.session
        if not session or self.query_one("#new_chat_btn", Button).disabled:
            return

        session.save()
        self.session = ConversationSession(session.agent_loop)

        self.query_one("#chat_log", RichLog).clear()
        chat_input = self.query_one("#chat_input", Input)
        chat_input.value = ""
        chat_input.focus()

        await self.populate_history_drawer()


if __name__ == "__main__":
    app = IPSolver()
    app.run()
