from ..l1_connection_shell.provider import Message, MessageRole, Provider, QueryError

EXIT_COMMANDS = ["exit", "quit"]
SUPPORTED_COMMANDS = []


def run_repl(provider: Provider):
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
            # Handle supported commands
            pass

        history.append(Message(MessageRole.USER, line))
        message = Message(MessageRole.USER, line)
        try:
            response: Message = provider.query("/chat", message).unwrap()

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


def command_handler(command: str) -> None:
    # Handle supported commands here
    return
