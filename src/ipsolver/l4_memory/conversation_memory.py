import json

from litellm import completion

from ipsolver.l1_connection_shell.provider import Message
from ipsolver.l4_memory.memory_store import MemoryStore


def load_conversation_context(store: MemoryStore, max_chars: int = 6000) -> str:
    """
    Load recent saved conversation blocks within a character budget.

    Include session records and legacy conversation-prefixed records, ordered from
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
            for record in store.recall("")
            # Keep legacy conversations and new records with explicit session metadata.
            if record.session_id is not None or record.title.startswith("conversation:")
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

    Each call saves a generated title associated with the given session.
    Repeated generated titles are rejected by the store.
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
        title=_get_conversation_title(history[0].content, store),
        fact=json.dumps(transcript, ensure_ascii=False),
        session_id=session_id,
    )


def _get_conversation_title(first_user_message: str, store: MemoryStore) -> str:
    """
    Generates a unique title for a conversation based on the session ID.

    Args:
        first_user_message: The first message from the user.
        store: The memory store.

    Returns:
        A string representing the unique title for the conversation.
    """
    existing_titles = ", ".join(record.title for record in store.recall(""))
    system_prompt = (
        "Generate a concise 3-5 word title for this prompt. Return ONLY the title. "
        "No quotes. You can't use any of the following titles as they are already in use: "
        f"{existing_titles}. You can just make up a new one if needed. If the prompt is empty, return 'Empty Prompt'."
    )

    response = completion(
        model="gemini/gemini-3.5-flash-lite",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": first_user_message},
        ],
        temperature=0.3,
        max_tokens=15,
    )

    return response.choices[0].message.content.strip()  # type: ignore
