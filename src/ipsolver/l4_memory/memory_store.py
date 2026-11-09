import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


class DuplicateEntryError(Exception):
    """Raised when attempting to add a memory with a title that already exists."""

    def __init__(self, message: str):
        super().__init__(message)


@dataclass(frozen=True)
class MemoryRecord:
    """
    A complete memory record, including every message of the conversation.

    Attributes:
        id: Unique identifier of the record.
        session_id: Identifier of the session this memory belongs to.
        started_at: When the conversation started.
        last_updated_at: When the record was last updated.
        title: Unique, human-readable title of the conversation.
        messages: The conversation as a list of {"role": ..., "content": ...} dicts.
    """

    id: int
    session_id: str
    started_at: datetime
    last_updated_at: datetime
    title: str
    messages: list[dict[str, str]]

    def to_dict(self) -> dict[str, object]:
        """The record as a JSON-serializable dict (the id is the key in the file)."""
        return {
            "session_id": self.session_id,
            "started_at": self.started_at.isoformat(),
            "last_updated_at": self.last_updated_at.isoformat(),
            "title": self.title,
            "messages": list(self.messages),
        }

    @classmethod
    def from_dict(cls, record_id: int, data: dict[str, object]) -> MemoryRecord:
        """Rebuilds a record from the dict written by to_dict."""
        return cls(
            id=record_id,
            session_id=str(data["session_id"]),
            started_at=datetime.fromisoformat(str(data["started_at"])),
            last_updated_at=datetime.fromisoformat(str(data["last_updated_at"])),
            title=str(data["title"]),
            messages=list(data["messages"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class MemoryFact:
    """
    A compact view of a memory record, small enough to hand to the LLM as an index.

    Attributes:
        id: Identifier of the underlying record.
        title: Title of the conversation.
        conversation_id: Identifier of the conversation (the record's session_id).
        created_at: When the conversation started.
    """

    id: int
    title: str
    conversation_id: str
    created_at: datetime


class MemoryStore:
    """
    A JSON-backed repository for conversation memories.

    All records live in one dictionary that mirrors the file: it is loaded once
    at startup and the whole file is rewritten (atomically) after every change,
    so memory and disk cannot drift apart.

    API:
        - remember(title, session_id, time, messages) -> MemoryRecord
        - forget(title) -> bool
        - recall(title) -> list[MemoryRecord]
        - get_full_memory_context() -> dict[str, MemoryFact]
    """

    def __init__(self, path_to_file: str = "data/memory.json"):
        self._memories_file = Path(path_to_file)
        self._records: dict[int, MemoryRecord] = {}
        self._load()

    def _load(self) -> None:
        """
        Loads every record from disk. A missing file means an empty store; an
        unreadable or malformed file is moved aside to '<name>.corrupt' and the
        store starts empty instead of crashing.
        """
        if not self._memories_file.exists():
            return
        try:
            raw = json.loads(self._memories_file.read_text(encoding="utf-8"))
            self._records = {
                int(key): MemoryRecord.from_dict(int(key), data)
                for key, data in raw.items()
            }
        except OSError, ValueError, KeyError, TypeError, AttributeError:
            # ValueError covers JSONDecodeError and bad timestamps/ids.
            # Keep the unreadable file as a backup so the next save cannot
            # silently destroy it, then start empty.
            self._records = {}
            backup = self._memories_file.with_name(
                self._memories_file.name + ".corrupt"
            )
            try:
                os.replace(self._memories_file, backup)
            except OSError:
                pass

    def _save(self) -> None:
        """
        Rewrites the whole file atomically: write to a temp file in the same
        directory, then rename it over the target, so a crash mid-write can never
        leave a half-written memory file.
        """
        self._memories_file.parent.mkdir(parents=True, exist_ok=True)
        raw = {str(key): record.to_dict() for key, record in self._records.items()}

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
        self,
        title: str,
        session_id: str,
        time: datetime,
        messages: list[dict[str, str]],
    ) -> MemoryRecord:
        """
        Creates a new memory record, saves it to disk, and returns it.

        Args:
            title: Unique title of the conversation.
            session_id: Identifier of the session the conversation belongs to.
            time: When the conversation started.
            messages: The conversation as {"role": ..., "content": ...} dicts.

        Raises:
            DuplicateEntryError: If a memory with the same title already exists.
        """
        if any(record.title == title for record in self._records.values()):
            raise DuplicateEntryError(f"Memory with title '{title}' already exists.")

        record = MemoryRecord(
            id=max(self._records, default=0) + 1,
            session_id=session_id,
            started_at=time,
            last_updated_at=time,
            title=title,
            messages=messages,
        )
        self._records[record.id] = record
        self._save()
        return record

    def forget(self, title: str) -> bool:
        """
        Removes the memory with exactly this title.

        Returns:
            True if it was removed, False if no memory has that title.
        """
        for key, record in self._records.items():
            if record.title == title:
                del self._records[key]
                self._save()
                return True
        return False

    def recall(self, title: str) -> list[MemoryRecord]:
        """
        Finds memories whose title contains the query (case-insensitive).

        Returns:
            The matching records, including their full messages.
        """
        query = title.strip().lower()
        return [r for r in self._records.values() if query in r.title.lower()]

    def get_full_memory_context(self) -> dict[str, MemoryFact]:
        """
        Returns a compact fact per memory, keyed by title, to hand to the LLM.
        Messages are left out on purpose; use recall for the full conversation.
        """
        return {
            record.title: MemoryFact(
                id=record.id,
                title=record.title,
                conversation_id=record.session_id,
                created_at=record.started_at,
            )
            for record in self._records.values()
        }
