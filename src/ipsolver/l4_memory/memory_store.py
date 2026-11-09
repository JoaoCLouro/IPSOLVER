import json
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


class DuplicateEntryError(Exception):
    """Raised when attempting to add a memory with a title that already exists."""

    def __init__(self, message: str):
        super().__init__(message)


@dataclass(frozen=True)
class MemoryRecord:
    """
    Represents a single memory record with a title, fact, and creation timestamp.

    Accessible attributes:
        - title (str): The unique identifier or summary for this memory.
        - fact (str): The detailed information to remember.
        - created_at (str): The timestamp when the memory was created, in ISO 860
    """

    title: str
    fact: str
    created_at: str
    session_id: str | None = None

    def to_dict(self) -> dict[str, str]:
        data = {"title": self.title, "data": self.fact, "created_at": self.created_at}
        if self.session_id is not None:
            data["session_id"] = self.session_id
        return data


class MemoryStore:
    """
    A JSON-backed repository for managing an agent's long-term memory.
    Handles persistent storage, memory retrieval, and substring-based searches.

    API:
        - remember(title: str, fact: str) -> MemoryRecord: Creates a new memory record. Raises DuplicateEntryError if the title already exists.
        - forget(title: str) -> bool: Removes a specific memory by its title.
        - recall(query: str) -> list[MemoryRecord]: Searches for memories containing the query.
        - get_full_memory_context() -> str: Returns all saved memory as a single string.
    """

    def __init__(self, path_to_file: str = "data/memory.json"):
        """
        Initializes the memory store and loads any existing records from disk into a cache
        dictionary (self.memories) to quicker access.

        Args:
            path_to_file (str): The file path where the JSON data will be saved.
        """
        self._memories_file = Path(path_to_file)
        self._memories: dict[str, MemoryRecord] = {}
        self._load()

    def _load(self) -> None:
        """Load title-keyed memories, accepting the previous integer-keyed format.

        Conversion happens in memory; the next successful save writes the
        title-keyed format. Unreadable files raise an error rather than being
        silently replaced with an empty store.
        """
        if not self._memories_file.exists():
            return
        raw = json.loads(self._memories_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("Memory file must contain an object of records.")

        memories: dict[str, MemoryRecord] = {}
        for key, data in raw.items():
            if not isinstance(data, dict):
                raise TypeError(f"Invalid memory record: {key}")
            if "messages" in data:
                # Accept conversations saved by the integer-keyed implementation.
                messages = data["messages"]
                if not isinstance(messages, list) or not all(
                    isinstance(message, dict)
                    and "role" in message
                    and isinstance(message.get("content"), str)
                    for message in messages
                ):
                    raise ValueError(f"Invalid conversation transcript: {key}")
                title = data["title"]
                fact = json.dumps(messages, ensure_ascii=False)
                created_at = data["started_at"]
            else:
                title = data["title"]
                fact = data["data"]
                created_at = data["created_at"]
            if not all(isinstance(value, str) for value in (title, fact, created_at)):
                raise ValueError(f"Invalid memory fields: {key}")
            if title in memories:
                raise DuplicateEntryError(f"Duplicate memory title in file: {title}")
            session_id = data.get("session_id")
            if session_id is not None and not isinstance(session_id, str):
                raise ValueError(f"Invalid session identifier: {key}")
            memories[title] = MemoryRecord(title, fact, created_at, session_id)
        self._memories = memories

    def _save(self) -> None:
        """
        Rewrites the whole file atomically: write to a temp file in the same
        directory, then rename it over the target, so a crash mid-write can never
        leave a half-written memory file.
        """
        self._memories_file.parent.mkdir(parents=True, exist_ok=True)
        raw = {title: record.to_dict() for title, record in self._memories.items()}

        fd, tmp_name = tempfile.mkstemp(
            dir=self._memories_file.parent, suffix=".tmp", text=True
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                json.dump(raw, tmp, indent=2, ensure_ascii=False)
            os.replace(tmp_name, self._memories_file)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def remember(
        self, title: str, fact: str, *, session_id: str | None = None
    ) -> MemoryRecord:
        """
        Creates a new memory record, saves it to disk, and returns the record.

        Args:
            title (str): The unique identifier/summary for this memory.
            fact (str): The detailed information to remember.
            session_id: Optional session identifier for a conversation record.

        Returns:
            MemoryRecord: The created record.

        Raises:
            DuplicateEntryError: If a memory with the same title already exists.
        """
        if self._memories.get(title):
            raise DuplicateEntryError(f"Memory with title '{title}' already exists.")

        record = MemoryRecord(title, fact, datetime.now(UTC).isoformat(), session_id)
        self._memories[title] = record

        try:
            self._save()
        except BaseException:
            self._memories.pop(title)
            raise
        return record

    def forget(self, title: str) -> bool:
        """
        Removes a specific memory by its key and updates the storage file.

        Args:
            title (str): The unique identifier of the memory to delete.

        Returns:
            bool: True if the memory was successfully deleted, False if it didn't exist.
        """
        record = self._memories.pop(title, None)
        if record is None:
            return False
        try:
            self._save()
        except BaseException:
            self._memories[title] = record
            raise
        return True

    def recall(self, query: str) -> list[MemoryRecord]:
        """
        Searches all stored memories for a specific phrase.

        Args:
            query (str): The substring to search for.

        Returns:
            list[MemoryRecord]: A list of records where the query appears in either the key or the fact.
        """
        clean_query = query.strip().lower()

        all_memories: list[MemoryRecord] = []
        for record in self._memories.values():
            if (
                clean_query in record.title.lower()
                or clean_query in record.fact.lower()
            ):
                all_memories.append(record)

        return all_memories

    def get_full_memory_context(self) -> str:
        """
        Searches and compacts all the saved context to hand to the llm

        Returns:
            str: All the context saved separated by a line separator ("\n"), or "No memories saved yet" if the memory data is empty.
        """
        if not self._memories:
            return "No memories saved yet"

        all_contexts: list[str] = []
        for record in self._memories.values():
            all_contexts.append(f"[{record.title}]: {record.fact}")

        return "\n".join(all_contexts)
