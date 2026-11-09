import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from ipsolver.l4_memory.models import (
    MEMORY_FILE_ADAPTER,
    MemoryRecord,
)


class DuplicateEntryError(Exception):
    """Raised when attempting to add a memory with a title that already exists."""

    def __init__(self, message: str):
        super().__init__(message)


class MemoryStore:
    """
    Persist Pydantic-validated memories in a title-keyed JSON file.

    Records are loaded once per instance. Changes rewrite the file using a
    temporary file and atomic replacement. Failed saves restore the affected
    in-memory entry. Separate instances do not synchronize their caches or
    coordinate concurrent writes.

    Recall searches both titles and fact text. Conversation selection and
    context size limits are handled by conversation_memory.
    """

    def __init__(self, path_to_file: str = "data/memory.json"):
        """
        Initialize the store and load any existing memory file.

        Args:
            path_to_file: JSON file path, relative to the working directory unless
                absolute. Defaults to 'data/memory.json'. A missing file creates an
                empty in-memory store; directories are created on the first save.

        Raises:
            ValidationError: If stored JSON or record fields are invalid.
            DuplicateEntryError: If stored records contain duplicate titles.
            OSError: If an existing file cannot be read.
        """
        self._memories_file = Path(path_to_file)
        self._memories: dict[str, MemoryRecord] = {}
        self._load()

    def _load(self) -> None:
        """
        Validate stored records and index them by their titles.

        Missing files are ignored. The cache is replaced only after all records
        have been validated. Invalid files are left untouched; no legacy-format
        conversion or corruption recovery is performed.

        Raises:
            ValidationError: If JSON or record fields fail Pydantic validation.
            DuplicateEntryError: If multiple records have the same title.
            OSError: If the file cannot be read.
        """
        if not self._memories_file.exists():
            return

        records = MEMORY_FILE_ADAPTER.validate_json(self._memories_file.read_bytes())

        memories: dict[str, MemoryRecord] = {}

        for record in records.values():
            if record.title in memories:
                raise DuplicateEntryError(
                    f"Duplicate memory title in file: {record.title}"
                )

            memories[record.title] = record

        self._memories = memories

    def _save(self) -> None:
        """
        Serialize the cache and atomically replace the memory file.

        Write UTF-8 JSON to a temporary file in the target directory, then replace
        the destination. Use the 'data' alias for fact text and omit None session
        IDs. Atomic replacement avoids exposing a partially written target file;
        it does not provide concurrent-writer coordination or fsync durability.

        Raises:
            PydanticSerializationError: If a record cannot be serialized.
            OSError: If directories, temporary files, or replacement operations fail.
        """
        self._memories_file.parent.mkdir(parents=True, exist_ok=True)
        payload = MEMORY_FILE_ADAPTER.dump_json(
            self._memories,
            by_alias=True,
            exclude_none=True,
            ensure_ascii=False,
            indent=2,
        )

        fd, tmp_name = tempfile.mkstemp(dir=self._memories_file.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as tmp:
                tmp.write(payload)
            os.replace(tmp_name, self._memories_file)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def remember(
        self, title: str, fact: str, *, session_id: str | None = None
    ) -> MemoryRecord:
        """
        Validate and persist a new record under its exact title.

        Assign a UTC creation timestamp. If saving fails, remove the newly added
        entry from the cache before propagating the error.

        Args:
            title: Unique, case-sensitive dictionary key for the memory.
            fact: Plain fact text or a JSON-encoded transcript. Transcript contents
                are validated separately by conversation_memory.
            session_id: Optional session identifier marking a conversation record.

        Returns:
            The validated record after it has been saved successfully.

        Raises:
            DuplicateEntryError: If the exact title already exists.
            ValidationError: If record fields have invalid types.
            OSError: If the memory file cannot be written.
        """
        if self._memories.get(title):
            raise DuplicateEntryError(f"Memory with title '{title}' already exists.")

        record = MemoryRecord(
            title=title,
            fact=fact,
            created_at=datetime.now(UTC).isoformat(),
            session_id=session_id,
        )
        self._memories[title] = record

        try:
            self._save()
        except BaseException:
            self._memories.pop(title)
            raise
        return record

    def forget(self, title: str) -> bool:
        """
        Delete a record by its exact title and persist the change.

        Restore the removed record in the cache if saving fails.

        Args:
            title: Exact, case-sensitive title of the record to remove.

        Returns:
            True after successful deletion, or False if the title does not exist.

        Raises:
            OSError: If the updated memory file cannot be written.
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
        Find records containing a substring in their title or fact text.

        Search the current cache without reading or changing the memory file.

        Args:
            query: Case-insensitive substring, with surrounding whitespace ignored.
                An empty or whitespace-only query matches every record.

        Returns:
            Matching records in cache insertion order, or an empty list.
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
        Format all cached memories as unbounded reference text.

        This method does not summarize, filter, or truncate records. Use
        load_conversation_context() for bounded conversation context.

        Returns:
            Newline-separated '[title]: fact' entries in cache insertion order,
            or 'No memories saved yet' when the store is empty.
        """
        if not self._memories:
            return "No memories saved yet"

        all_contexts: list[str] = []
        for record in self._memories.values():
            all_contexts.append(f"[{record.title}]: {record.fact}")

        return "\n".join(all_contexts)
