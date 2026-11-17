from ipsolver.l1_connection_shell.provider import QueryError
from ipsolver.l3_loops.agentloop import AgentLoop
from ipsolver.l3_loops.session import ConversationSession
from ipsolver.l4_memory.conversation_memory import (
    load_conversation_context,
    save_buffer,
)

EXIT_COMMANDS = ["exit", "quit"]
SUPPORTED_COMMANDS: list[str] = []

# Expose for tests that patch repl.load_conversation_context / save_buffer
__all__ = ["load_conversation_context", "run_repl", "save_buffer"]


def run_repl(agent_loop: AgentLoop):
    session = ConversationSession(agent_loop)

    try:
        while True:
            try:
                line = input(">>> ").strip()
            except EOFError, KeyboardInterrupt:
                print("\nBye!")
                break

            if not line:
                continue

            if line in EXIT_COMMANDS:
                print("Bye!")
                break

            if line.startswith("/"):
                pass

            try:
                response = session.submit(line)

                if response.content:
                    for chunk in response.content:
                        print(chunk, end="", flush=True)
                    print()

                elif getattr(response, "tool_calls", None):
                    print(f"\n[ACTION] Model executed tools: {response.tool_calls}")

                else:
                    print(
                        "\n[WARNING] Model returned completely empty content and no tool calls."
                    )

            except QueryError as e:
                print(f"Query error: {e}")
                continue

    finally:
        session.save()
