import json

from litellm import completion

from ipsolver.l1_connection_shell.provider import Message
from ipsolver.l4_memory.memory_store import MemoryStore


def load_conversation_context(store: MemoryStore) -> list[str]:
    """
    Returns a list of conversation titles from the memory store.
    Simplified to return only the titles of saved conversations, without their content.
    Returning the full content of conversations is not necessary for the REPL context
    as store already provides the ability to recall specific conversations when needed,
    and this approach avoids overwhelming the user with too much information.

    Args:
        store: Memory store containing the saved conversations.

    Returns:
        A list of conversation titles as strings, or an empty list if no
        valid conversations are available.
    """

    return [title for title in store.get_full_memory_context()]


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

    transcript: list[dict[str, str]] = [
        {"role": str(message.role.value), "content": message.content}
        for message in history
    ]

    store.remember(
        # Using UUID to ensure each title is unique
        title=f"conversation:{_get_conversation_title(history[0].content, store)}:{session_id}",
        fact=json.dumps(transcript, ensure_ascii=False),
    )


def _get_conversation_title(first_user_message: str, store: MemoryStore) -> str:
    """
    Generates a unique title for a conversation based on the session ID.

    Args:
        session_id: Identifier of the session.

    Returns:
        A string representing the unique title for the conversation.
    """
    existing_titles = ", ".join(load_conversation_context(store))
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
