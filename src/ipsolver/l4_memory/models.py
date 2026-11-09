from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class ConversationMessage(BaseModel):
    """
    A message stored in a conversation transcript.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    # Existing files contain both numeric and string role values.
    role: str | int
    content: str


TRANSCRIPT_ADAPTER = TypeAdapter(list[ConversationMessage])


class MemoryRecord(BaseModel):
    """
    A persistent memory, identified by its title.
    """

    model_config = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
        populate_by_name=True,
    )

    title: str
    fact: str = Field(alias="data")
    created_at: str
    session_id: str | None = None


MEMORY_FILE_ADAPTER = TypeAdapter(dict[str, MemoryRecord])
