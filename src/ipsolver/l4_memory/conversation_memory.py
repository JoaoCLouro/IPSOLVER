import json
from uuid import uuid4

from ipsolver.l1_connection_shell.provider import Message
from ipsolver.l4_memory.memory_store import MemoryStore


def load_conversation_context(store: MemoryStore, max_chars: int = 6000) -> str:
    """
    Load recent saved conversation blocks within a character budget.

    Include only records whose titles start with 'conversation:', ordered from
    newest to oldest. Skip empty or invalid transcripts and truncate conversation blocks
    as needed to stay within the budget.

    Args:
        store: Memory store containing the saved conversations.
        max_chars: Maximum number of characters in the returned text, including
            conversation headings and separators. Defaults to 6000. This is not a
            token limit or a limit on the complete model context.

    Returns:
        Conversation blocks as a single string, or an empty string if no
        valid conversations are available or max_chars is zero or negative.
    """
    if max_chars <= 0:
        return ""

    records = sorted(
        (
            record
            for record in store.recall("conversation:")
            # recall() also matches content; only this title prefix marks conversations.
            if record.title.startswith("conversation:")
        ),
        key=lambda record: record.created_at,
        reverse=True,  # Give the newest conversations priority within the budget.
    )
    conversation_blocks: list[str] = []
    remaining = max_chars
    for record in records:
        # Skip records that do not match the expected conversation format.
        try:
            transcript = json.loads(record.fact)
        except json.JSONDecodeError:
            continue
        if not isinstance(transcript, list) or not transcript:
            continue
        if not all(
            isinstance(message, dict)
            and "role" in message
            and isinstance(message.get("content"), str)
            for message in transcript
        ):
            continue

        conversation_block = f"Saved conversation ({record.created_at}):\n{record.fact}"
        # Keep the beginning of the block, up to the remaining character budget.
        conversation_block = conversation_block[:remaining]
        conversation_blocks.append(conversation_block)
        # Reserve two characters for the "\n\n" separator between blocks.
        remaining -= len(conversation_block) + 2
        if remaining <= 0:
            break

    return "\n\n".join(conversation_blocks)


def save_buffer(store: MemoryStore, session_id: str, history: list[Message]) -> None:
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
