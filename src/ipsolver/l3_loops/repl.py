from uuid import uuid4

from ipsolver.l3_loops.agentloop import AgentLoop
from ipsolver.l4_memory.conversation_memory import save_buffer
from ipsolver.l4_memory.memory_store import MemoryStore

from ..l1_connection_shell.provider import Message, MessageRole, QueryError

EXIT_COMMANDS = ["exit", "quit"]
SUPPORTED_COMMANDS = []


def run_repl(agent_loop: AgentLoop):
    store = MemoryStore("data/memory.json")
    session_id = uuid4().hex
    history: list[Message] = []

    try:
        while True:
            try:
                line = input(">>> ").strip()
                # Handle input potentially
            except EOFError, KeyboardInterrupt:
                break

            if not line:
                continue

            if line in EXIT_COMMANDS:
                print("Bye!")
                break

            if line.startswith("/"):
                # Handle supported skills
                # To implement later
                pass

            history.append(Message(MessageRole.USER, line))
            try:
                response: Message = agent_loop.run(line, history)

                role: MessageRole = response.role

                if response.content:
                    for chunk in response.content:
                        print(chunk, end="", flush=True)
                    print()  # Print a newline after the response

                elif getattr(response, "tool_calls", None):
                    print(f"\n[ACTION] Model executed tools: {response.tool_calls}")

                else:
                    print(
                        "\n[WARNING] Model returned completely empty content and no tool calls."
                    )

            except QueryError as e:
                print(f"Query error: {e}")
                role = MessageRole.SYSTEM
                # Handle query errors gracefully
                continue

            history.append(Message(role, str(response)))

    finally:
        try:
            save_buffer(store, session_id, history)
        except OSError as exc:
            print(f"Could not save conversation memory: {exc}")
