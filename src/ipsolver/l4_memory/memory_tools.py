from ipsolver.l2_tools.implementations import registry
from ipsolver.l4_memory.memory_store import MemoryStore

store = MemoryStore()


@registry.register
def forget(title: str) -> str:
    """
    Deletes a previously saved conversation from memory by its exact title.
    Use this tool when the user explicitly asks you to forget a past conversation, or when a saved conversation is outdated and should be removed.

    Args:
        title: The exact title of the conversation to delete, as listed in your memory index.

    Returns:
        A string confirming the conversation was deleted, or an error message if no conversation has that title.
    """
    if store.forget(title):
        return f"Successfully forgot the conversation titled '{title}'."
    return f"Failed to forget '{title}': no saved conversation has that exact title."


@registry.register
def recall(query: str) -> str:
    """
    Retrieves the full text of past conversations whose title contains the query.
    Your memory index only lists conversation titles; use this tool when a title suggests a past conversation holds context you need that isn't already in your system prompt.

    Args:
        query: A word or phrase to look for in conversation titles (case-insensitive).

    Returns:
        The matching conversations, each with its title, session, start time and messages, or a message saying no conversation matched.
    """
    records = store.recall(query)

    if not records:
        return f"No conversations found with a title matching '{query}'."

    conversations: list[str] = []
    for record in records:
        header = (
            f"[{record.title}] "
            f"(session {record.session_id}, started {record.started_at:%Y-%m-%d %H:%M})"
        )
        transcript = "\n".join(
            f"{message['role']}: {message['content']}" for message in record.messages
        )
        conversations.append(f"{header}\n{transcript}")

    return "\n\n".join(conversations)
