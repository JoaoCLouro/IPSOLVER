from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Footer, Header, Input, RichLog, Static

# PLACEHOLDERS
MOCK_AGENT_RESPONSE = "[Mock response from local Ollama model]"
SYSTEM_GREETING = "[bold #00f3ff]System:[/bold #00f3ff] Welcome to IPSolver. Ready."
USER_STOPPED_MSG = "[bold #ff003c]System:[/bold #ff003c] Generation stopped by user."
AGENT_THINKING_MSG = "[bold #b900ff]Agent:[/bold #b900ff] Thinking..."
MOCK_HISTORY = [
    "Help me with my IP project",
    "Explain GBN vs. SR",
    "What's gerrymandering?",
]


class IPSolver(App):
    """A CLI UI for IPSolver made with textual"""

    # STYLING
    # MOVING THIS LATER TO CUSTOM .TCSS
    CSS = """
    Screen {
        background: #09090b;
        color: #e4e4e7;
    }

    Header {
        background: #09090b;
        color: #e4e4e7;
    }

    HeaderTitle {
        color: #00f3ff;
        text-style: bold;
    }

    HeaderClock {
        color: #b900ff; /* Neon Purple clock */
    }

    Footer {
        background: #09090b;
    }

    FooterKey {
        background: transparent;
        color: #e4e4e7;
    }

    FooterKey .footer-key--key {
        color: #ff007f;
        background: transparent;
        text-style: bold;
    }

    FooterKey .footer-key--description {
        color: #b900ff;
        background: transparent;
    }

    #main_area {
        height: 100%;
        transition: offset-x 400ms in_out_cubic;
    }

    #chat_log {
        height: 1fr;
        border: double #00f3ff;
        background: transparent;
        padding: 0 1;
        transition: offset-x 400ms in_out_cubic;
        scrollbar-size: 0 0;
    }

    #input_area {
        height: auto;
        dock: bottom;
        transition: offset-x 200ms in_out_cubic;
    }

    #chat_input {
        width: 1fr;
        background: transparent;
        border: double #ff007f;
        transition: offset-x 200ms in_out_cubic;
    }

    #stop_btn {
        display: none;
        width: 10;
        margin-top: 1;
        background: #ff003c;
        color: white;
        text-style: bold;
        border: none;
        transition: offset-x 400ms in_out_cubic;
    }

    #stop_btn:hover {
        pointer: pointer;
        background: #ff3366;
    }

    #stop_btn.visible {
        display: block;
    }

    #history_drawer {
        dock: right;
        width: 30;
        background: #09090b;
        height: 100%;
        border: double #b900ff;
        display: none;
        padding: 1;
        transition: offset-x 400ms in_out_cubic;
    }

    #history_drawer.visible {
        display: block;
    }

    .drawer_title {
        text-align: center;
        text-style: bold;
        color: #b900ff;
        padding-bottom: 1;
        transition: offset-x 400ms in_out_cubic;
    }

    .history_item {
        width: 100%;
        color:  #b900ff;
        margin-bottom: 1;
        padding: 1 1;
        border: none;
        transition: offset-x 400ms in_out_cubic;
    }

    .history_item:hover {
        background: #ff007f;
        color: #09090b;
        pointer: pointer;
    }
    """

    BINDINGS = [  # noqa: RUF012
        ("h", "toggle_history", "History"),
        ("c", "enable_chat", "Chat"),
        ("escape", "stop_action", "Stop / Unfocus"),
        ("q", "quit", "Quit"),
    ]

    # ESTRUTURA PRINCIPAL
    def compose(self) -> ComposeResult:
        yield Header()

        with Horizontal():
            with Vertical(id="main_area"):
                yield RichLog(id="chat_log", wrap=True, markup=True)
                with Horizontal(id="input_area"):
                    yield Input(
                        id="chat_input", placeholder="Press 'c' to type a message..."
                    )
                    yield Button("STOP", id="stop_btn")

            with VerticalScroll(id="history_drawer"):
                yield Static("PREVIOUS CHATS", classes="drawer_title")
                for item in MOCK_HISTORY:
                    yield Button(item, classes="history_item")

        yield Footer()

    # ACTIONS AND KEYBINDS
    def on_mount(self) -> None:
        log = self.query_one(RichLog)
        log.write(SYSTEM_GREETING)

    def action_toggle_history(self) -> None:
        drawer = self.query_one("#history_drawer")
        drawer.toggle_class("visible")

    def action_enable_chat(self) -> None:
        self.query_one(Input).focus()

    def action_stop_action(self) -> None:
        self.app.set_focus(None)
        self.workers.cancel_all()
        self.query_one("#stop_btn").remove_class("visible")
        self.query_one("#chat_input").disabled = False

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "stop_btn":
            self.action_stop_action()
            self.query_one(RichLog).write(USER_STOPPED_MSG)

    async def on_input_submitted(self, message: Input.Submitted) -> None:
        user_text = message.value.strip()
        if not user_text:
            return

        log = self.query_one(RichLog)
        log.write(f"[bold #ff007f]You:[/bold #ff007f] {user_text}")
        message.control.value = ""

        self.query_one("#chat_input").disabled = True
        self.query_one("#stop_btn").add_class("visible")
        self.run_agent_query(user_text)

    # AGENT INTERACTION
    @work(thread=True)
    async def run_agent_query(self, query: str) -> None:
        log = self.query_one(RichLog)
        log.write(AGENT_THINKING_MSG)

        # IMPLEMENT ACTUAL INTERACTION HERE
        import asyncio

        await asyncio.sleep(3)
        self.app.call_from_thread(self._finish_generation, MOCK_AGENT_RESPONSE)

    def _finish_generation(self, text: str) -> None:
        self.query_one(RichLog).write(f"[bold #00f3ff]Agent:[/bold #00f3ff] {text}")
        self.query_one("#stop_btn").remove_class("visible")
        input_widget = self.query_one("#chat_input")
        input_widget.disabled = False
        input_widget.focus()


if __name__ == "__main__":
    app = IPSolver()
    app.run()
