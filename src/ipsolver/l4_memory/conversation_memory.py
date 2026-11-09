import datetime

from litellm import completion

from ipsolver.l1_connection_shell.provider import Message
from ipsolver.l4_memory.memory_store import MemoryFact, MemoryStore


def load_conversation_context(store: MemoryStore) -> dict[str, MemoryFact]:
    """
    Returns a dictionary of conversation titles and their corresponding memory facts from the memory store.
    Returns Facts for all conversations, including those that have been recalled or are currently active.
    A Fact makes used memory smaller and more efficient to pass to the llm, as it only contains the title, id, conversation_id, and created_at timestamp.

    Args:
        store: Memory store containing the saved conversations.

    Returns:
        dict[str, MemoryFact]: A dictionary where the keys are the titles of the conversations and the values are the corresponding memory facts.
    """
    return store.get_full_memory_context()


def save_buffer(
    store: MemoryStore,
    session_id: str,
    history: list[Message],
    time: datetime.datetime,
) -> None:
    """
    Persist a non-empty conversation buffer as a JSON-encoded memory.

    Each call creates a unique entry associated with the given session.
    The original history is not modified or cleared.

    Args:
        store: Memory store used to persist the conversation.
        session_id: Identifier of the session this buffer belongs to.
        history: Messages to save, including their roles and content.
    """

    if not history:
        return

    transcript: list[dict[str, str]] = [
        {"role": str(message.role.value), "content": message.content}
        for message in history
    ]

    store.remember(
        title=_get_conversation_title(history[0].content, store),
        session_id=session_id,
        time=time,
        messages=transcript,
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
    existing_titles = ", ".join(store.get_full_memory_context().keys())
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
