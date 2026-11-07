import json
from uuid import uuid4

from src.ipsolver.l1_connection_shell.provider import Message
from src.ipsolver.l4_memory.memory_store import MemoryStore


def save_buffer(store: MemoryStore, session_id: str, history: list[Message]):
    """
    Persist a non-empty conversation buffer as a JSON-encoded memory.

    Each call creates a unique entry associated with the given session.
    The original history is not modified or cleared.

    Args:
        store: Memory store used to persist the conversation.
        session_id: Identifier of the session this buffer belongs to.
        history: Messages to save, including their roles and content.

    Returns:
        None.
    """

    if not history:
        return

    transcript = [
        {"role": message.role.value, "content": message.content} for message in history
    ]

    store.remember(
        # Using UUID to ensure each title is unique
        title=f"conversation:{session_id}:{uuid4().hex}",
        fact=json.dumps(transcript, ensure_ascii=False),
    )
