from ipsolver.l2_tools.agentloop import AgentLoop

from ..l1_connection_shell.provider import Message, MessageRole, QueryError

EXIT_COMMANDS = ["exit", "quit"]
SUPPORTED_COMMANDS = []


def run_repl(agent_loop: AgentLoop):
    history: list[Message] = []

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
            for chunk in str(response):
                print(chunk, end="", flush=True)
            print()  # Print a newline after the response

        except QueryError as e:
            print(f"Query error: {e}")
            role = MessageRole.SYSTEM
            # Handle query errors gracefully
            continue

        history.append(Message(role, str(response)))
