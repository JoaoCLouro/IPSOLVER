from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class ConversationMessage(BaseModel):
    """
    Validate the role and content of a stored conversation message.

    Field types are strict and unexpected fields are rejected. Roles accept
    strings or integers to match the provider's MessageRole values; membership
    in MessageRole is not validated.

    Attributes:
        role: Provider role value identifying the message sender.
        content: Message text, including an empty string when applicable.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    # Existing files contain both numeric and string role values.
    role: str | int
    content: str


TRANSCRIPT_ADAPTER = TypeAdapter(list[ConversationMessage])


class MemoryRecord(BaseModel):
    """
    Represent an immutable memory record identified by its title.

    Field types are strict and unexpected fields are rejected. The Python field
    'fact' uses the JSON alias 'data'; construction accepts either name.
    Timestamps remain strings and are not validated as datetime values.

    Attributes:
        title: Unique title used as the store's dictionary key.
        fact: Plain fact text or a JSON-encoded conversation transcript.
        created_at: Creation timestamp, written in UTC ISO format by the store.
        session_id: Session identifier for conversations, or None for ordinary
            facts. Records without a session ID are excluded from automatic
            conversation context loading.
    """

    model_config = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
        populate_by_name=True,
    )

    title: str
    fact: str = Field(validation_alias="data", serialization_alias="data")
    created_at: str
    session_id: str | None = None


MEMORY_FILE_ADAPTER = TypeAdapter(dict[str, MemoryRecord])
