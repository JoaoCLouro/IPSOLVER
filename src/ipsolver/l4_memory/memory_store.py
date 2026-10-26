import json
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

    def to_dict(self) -> dict[str, str]:
        return {"title": self.title, "data": self.fact, "created_at": self.created_at}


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
        # Hashed dict with a key as a hash of the title filed in the `MemoryRecord` and the value as the `MemoryRecord` object itself.
        self._memories: dict[int, MemoryRecord] = {}
        self._load()

    def _load(self):
        """
        Reads the JSON file from disk and populates the cache dictionary.
        Fails silently and initializes an empty dictionary if the file is missing or corrupted.

        """
        # If file does not exist, we don't need to load anything.
        if not self._memories_file.exists():
            return

        # Load the JSON data from the file and convert it into MemoryRecord objects.
        try:
            with self._memories_file.open("r", encoding="utf-8") as m:
                # Load the raw JSON data into a dictionary
                # (dict [str, dict[str, str]] corresponds to a dictionary with string key as the hash of the title
                # and the inner dictionary as the MemoryRecord data).
                raw_data: dict[str, dict[str, str]] = json.load(m)
                # Convert the raw data into MemoryRecord objects and store them in the _memories dictionary.
                self._memories: dict[int, MemoryRecord] = {
                    int(key): MemoryRecord(
                        title=record["title"],
                        fact=record["data"],
                        created_at=record["created_at"],
                    )
                    for key, record in raw_data.items()
                }

        except json.JSONDecodeError:
            # [DEBUG]
            # print(f"Warning: Failed to decode JSON from {self._memories_file}. Starting with an empty memory store.")
            self._memories = {}
        except OSError:
            # [DEBUG]
            # print(f"Warning: Failed to read {self._memories_file}. Starting with an empty memory store.")
            self._memories = {}

    def _save(self):
        """
        Writes the current cache memory to the JSON file.
        Automatically creates any missing parent directories if needed.
        """
        # Ensure the parent directory exists before writing to the file
        self._memories_file.parent.mkdir(parents=True, exist_ok=True)

        # Convert the MemoryRecord objects into dictionaries for JSON serialization
        raw_data = {
            memory_key: memory.to_dict()
            for memory_key, memory in self._memories.items()
        }

        with self._memories_file.open("w", encoding="utf-8") as m:
            json.dump(raw_data, m, indent=2)

    def remember(self, title: str, fact: str) -> MemoryRecord:
        """
        Creates a new memory record, saves it to disk, and returns the record.

        Args:
            title (str): The unique identifier/summary for this memory.
            fact (str): The detailed information to remember.

        Returns:
            MemoryRecord: The created record.

        Raises:
            DuplicateEntryError: If a memory with the same title already exists.
        """

        key = hash(title)

        if self._memories.get(key):
            raise DuplicateEntryError(f"Memory with title '{title}' already exists.")

        record = MemoryRecord(title, fact, datetime.now(UTC).isoformat())
        self._memories[key] = record

        self._save()
        return record

    def forget(self, title: str) -> bool:
        """
        Removes a specific memory by its key and updates the storage file.

        Args:
            title (str): The unique identifier of the memory to delete.

        Returns:
            bool: True if the memory was successfully deleted, False if it didn't exist.
        """
        key = hash(title)
        try:
            self._memories.pop(key)
            self._save()
            return True
        except KeyError:
            return False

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
