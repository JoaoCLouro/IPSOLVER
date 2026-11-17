import logging
import os
import socket
from datetime import datetime
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

from rich.markup import escape
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.theme import Theme
from textual.widgets import Button, Footer, Input, RichLog, Static

from ipsolver.defaults import OLLAMA_LOCAL_URL, SANDBOX_LOCAL_URL
from ipsolver.l1_connection_shell.provider import Provider, QueryError, SandBox
from ipsolver.l2_tools.implementations import registry
from ipsolver.l3_loops.agentloop import AgentLoop
from ipsolver.l3_loops.session import ConversationSession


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

MOCK_HISTORY = [
    "Help me with my IP project",
    "Explain GBN vs. SR",
    "What's gerrymandering?",
]

# CUSTOM THEMES
DARK_THEME = Theme(
    name="ipsolver-dark",
    primary="#00f3ff",
    secondary="#ff007f",
    accent="#b900ff",
    foreground="#e4e4e7",
    background="#09090b",
    surface="#18181b",
    error="#ff003c",
    dark=True,
)

LIGHT_THEME = Theme(
    name="ipsolver-light",
    primary="#2563eb",
    secondary="#4f46e5",
    accent="#0d9488",
    foreground="#1e293b",
    background="#f8fafc",
    surface="#e2e8f0",
    error="#dc2626",
    dark=False,
)

CHRISTMAS_THEME = Theme(
    name="ipsolver-christmas",
    primary="#16a34a",
    secondary="#dc2626",
    accent="#eab308",
    foreground="#fefce8",
    background="#0a1610",
    surface="#132a1e",
    error="#f87171",
    dark=True,
)

MEADOW_THEME = Theme(
    name="ipsolver-meadow",
    primary="#1e6f50",
    secondary="#8b1e3f",
    accent="#b58900",
    foreground="#1c241b",
    background="#eef3ea",
    surface="#dce6d5",
    error="#b91c1c",
    dark=False,
)

ALIEN_THEME = Theme(
    name="ipsolver-alien",
    primary="#39ff14",
    secondary="#00e676",
    accent="#a3e635",
    foreground="#dcfce7",
    background="#031208",
    surface="#0a2915",
    error="#ff3b30",
    dark=True,
)

REDBULL_THEME = Theme(
    name="ipsolver-redracing",
    primary="#ff1e38",
    secondary="#ffd60a",
    accent="#ffffff",
    foreground="#ffffff",
    background="#1c0408",
    surface="#330810",
    error="#ff4d6d",
    dark=True,
)

DARK_BLUE_THEME = Theme(
    name="ipsolver-darkblue",
    primary="#38bdf8",
    secondary="#818cf8",
    accent="#2dd4bf",
    foreground="#e2e8f0",
    background="#060d1f",
    surface="#0f1e3d",
    error="#fb7185",
    dark=True,
)

THEME_SUBTITLES = {
    "ipsolver-dark": "Stark Neon",
    "ipsolver-light": "Daylight",
    "ipsolver-darkblue": "Nightlight",
    "ipsolver-meadow": "Sebille",
    "ipsolver-alien": "Alien Space",
    "ipsolver-redracing": "Racing Red",
    "ipsolver-christmas": "Xmas",
}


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
        "ipsolver-darkblue",
        "ipsolver-meadow",
        "ipsolver-alien",
        "ipsolver-redracing",
        "ipsolver-christmas",
    )

    def __init__(self) -> None:
        super().__init__()
        self.provider: Provider | None = None
        self.sandbox: SandBox | None = None
        self.session: ConversationSession | None = None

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
                    yield Button("STOP", id="stop_btn")

            with VerticalScroll(id="history_drawer"):
                yield Static("PREVIOUS CHATS", classes="drawer_title")
                for item in MOCK_HISTORY:
                    yield Button(item, classes="history_item")

        yield Footer()

    def on_mount(self) -> None:
        for theme in (
            DARK_THEME,
            LIGHT_THEME,
            CHRISTMAS_THEME,
            DARK_BLUE_THEME,
            MEADOW_THEME,
            ALIEN_THEME,
            REDBULL_THEME,
        ):
            self.register_theme(theme)
        self.theme = self.THEME_ORDER[0]

        self._update_clock()
        self.set_interval(1, self._update_clock)

        self.check_connections()
        self.set_interval(10, self.check_connections)

        self.query_one("#chat_input").disabled = True
        self.init_backend()

    @work(thread=True)
    def init_backend(self) -> None:
        log = self.query_one(RichLog)
        c = self.current_theme
        try:
            self.app.call_from_thread(
                log.write,
                f"[bold {c.primary}]System:[/bold {c.primary}] Initializing Provider and Sandbox...",
            )
            self.provider = Provider(model=os.getenv("OLLAMA_MODEL", "qwen3:1.7b"))
            self.sandbox = SandBox()
            agent_loop = AgentLoop(
                client=self.provider, sandbox=self.sandbox, registry=registry
            )
            self.session = ConversationSession(agent_loop)

            self.app.call_from_thread(
                log.write,
                f"[bold {c.primary}]System:[/bold {c.primary}] Connected. Welcome to IPSolver. Ready.",
            )
            self.app.call_from_thread(self._enable_input)
        except QueryError as e:
            self.app.call_from_thread(
                log.write,
                f"[bold {c.error}]System Error:[/bold {c.error}] {e}",
            )
        except (RuntimeError, OSError) as e:
            self.app.call_from_thread(
                log.write,
                f"[bold {c.error}]System Error:[/bold {c.error}] Failed to initialize backend: {e}",
            )

    def _enable_input(self) -> None:
        inp = self.query_one("#chat_input", Input)
        inp.disabled = False
        inp.placeholder = "Press 'c' to type a message..."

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
        self.query_one("#header_clock", Static).update(
            datetime.now().strftime("%H:%M:%S")
        )

    @work(thread=True)
    def check_connections(self) -> None:
        ollama_ok = self._ping_port(*OLLAMA_HOST)
        sandbox_ok = self._ping_port(*SANDBOX_HOST)
        self.app.call_from_thread(self._render_health, ollama_ok, sandbox_ok)

    @staticmethod
    def _ping_port(host: str, port: int, timeout: float = 0.5) -> bool:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    def _render_health(self, ollama_ok: bool, sandbox_ok: bool) -> None:
        o_dot = "[bold green]●[/bold green]" if ollama_ok else "[bold red]●[/bold red]"
        s_dot = "[bold green]●[/bold green]" if sandbox_ok else "[bold red]●[/bold red]"
        self.query_one("#header_health", Static).update(
            f"Health Status: {o_dot} Ollama  {s_dot} Sandbox"
        )

    def action_toggle_history(self) -> None:
        drawer = self.query_one("#history_drawer")
        drawer.toggle_class("visible")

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
        self.workers.cancel_all()
        self.query_one("#stop_btn").remove_class("visible")
        if self.session:
            self.query_one("#chat_input").disabled = False

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "stop_btn":
            self.action_stop_action()
            c = self.current_theme
            self.query_one(RichLog).write(
                f"[bold {c.error}]System:[/bold {c.error}] Generation stopped by user."
            )

    async def on_input_submitted(self, message: Input.Submitted) -> None:
        user_text = message.value.strip()
        if not user_text or not self.session:
            return

        c = self.current_theme
        log = self.query_one(RichLog)
        log.write(f"[bold {c.secondary}]You:[/bold {c.secondary}] {escape(user_text)}")
        message.control.value = ""

        self.query_one("#chat_input").disabled = True
        self.query_one("#stop_btn").add_class("visible")
        self.run_agent_query(user_text)

    @work(thread=True, exclusive=True)
    def run_agent_query(self, query: str) -> None:
        c = self.current_theme
        log = self.query_one(RichLog)
        self.app.call_from_thread(
            log.write, f"[bold {c.accent}]Agent:[/bold {c.accent}] Thinking..."
        )

        try:
            assert self.session is not None
            response = self.session.submit(query)
            self.app.call_from_thread(self._finish_generation, response.content)
        except QueryError as e:
            self.app.call_from_thread(self._finish_generation, f"Query error: {e}")
        except (OSError, RuntimeError, ValueError, AssertionError) as e:
            self.app.call_from_thread(self._finish_generation, f"Error: {e}")

    def _finish_generation(self, text: str) -> None:
        c = self.current_theme
        self.query_one(RichLog).write(
            f"[bold {c.primary}]Agent:[/bold {c.primary}] {escape(text)}"
        )
        self.query_one("#stop_btn").remove_class("visible")
        input_widget = self.query_one("#chat_input")
        input_widget.disabled = False
        input_widget.focus()


if __name__ == "__main__":
    app = IPSolver()
    app.run()
