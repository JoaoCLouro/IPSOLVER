from litellm import completion
from pydantic import ValidationError

from ipsolver.l1_connection_shell.provider import Message
from ipsolver.l4_memory.memory_store import MemoryStore
from ipsolver.l4_memory.models import TRANSCRIPT_ADAPTER, ConversationMessage


def load_conversation_context(store: MemoryStore, max_chars: int = 6000) -> str:
    """
    Build bounded reference text from recent saved conversations.

    Select records with a session ID and order them by descending creation
    timestamp text. Validate transcripts with Pydantic, skipping invalid or
    empty ones. Join timestamped blocks with blank lines, truncating the final
    block if needed; truncation may cut through a message or JSON value.

    Args:
        store: Memory store whose cached conversation records will be read.
        max_chars: Maximum returned characters, including headings and
            separators. Defaults to 6000. This is not a token limit or a limit
            on the complete model context.

    Returns:
        Historical conversation blocks, or an empty string if no valid
        conversations fit the selection or max_chars is zero or negative.
    """
    if max_chars <= 0:
        return ""

    records = sorted(
        (record for record in store.recall("") if record.session_id is not None),
        key=lambda record: record.created_at,
        reverse=True,  # Give the newest conversations priority within the budget.
    )
    conversation_blocks: list[str] = []
    remaining = max_chars
    for record in records:
        # Skip records that do not match the expected conversation format.
        try:
            transcript = TRANSCRIPT_ADAPTER.validate_json(record.fact)
        except ValidationError:
            continue
        if not transcript:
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
    Validate and save a non-empty conversation under an LLM-generated title.

    Serialize message roles and content as a JSON list and associate the record
    with the supplied session. Empty histories are ignored. The input list is
    not modified, and tool metadata is not archived.

    Args:
        store: Memory store used to persist the transcript.
        session_id: Identifier of the session that produced the messages.
        history: Ordered messages to save. The first message's content is used
            to generate the title.

    Returns:
        None.

    Raises:
        ValidationError: If message or record fields fail validation.
        DuplicateEntryError: If the model generates an existing title.
        OSError: If persistence fails.
    """

    if not history:
        return

    transcript = [
        ConversationMessage(role=message.role.value, content=message.content)
        for message in history
    ]

    store.remember(
        title=_get_conversation_title(history[0].content, store),
        fact=TRANSCRIPT_ADAPTER.dump_json(transcript, ensure_ascii=False).decode(
            "utf-8"
        ),
        session_id=session_id,
    )


def _get_conversation_title(first_user_message: str, store: MemoryStore) -> str:
    """
    Request a short conversation title from Gemini through LiteLLM.

    Supply existing titles in the prompt to discourage duplicates. The model
    response is not checked for uniqueness; MemoryStore enforces that on save.

    Args:
        first_user_message: First message text used as the title's subject.
        store: Memory store supplying the titles already in use.

    Returns:
        Generated title text with surrounding whitespace removed.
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
