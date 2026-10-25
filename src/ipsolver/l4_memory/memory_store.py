import json
from datetime import UTC, datetime
from pathlib import Path

from src.ipsolver.l4_memory.memory_record import MemoryRecord


class MemoryStore:
    """
    A JSON-backed repository for managing an agent's long-term memory.
    Handles persistent storage, memory retrieval, and substring-based searches.
    """

    def __init__(self, path_to_file: str = "data/memory.json"):
        """
        Initializes the memory store and loads any existing records from disk into a cache
        dictionary (self.memories) to quicker access.

        Args:
            path_to_file (str): The file path where the JSON data will be saved.
        """
        self.memories_file = Path(path_to_file)
        self.memories: dict[str, MemoryRecord] = {}
        self._load()

    def _load(self) -> None:
        """
        Reads the JSON file from disk and populates the cache dictionary.
        Fails silently and initializes an empty dictionary if the file is missing or corrupted.
        """
        if not self.memories_file.exists():
            return

        try:
            with self.memories_file.open("r", encoding="utf-8") as m:
                raw_data: dict[str, dict] = json.load(m)

            self.memories = {
                memory_key: MemoryRecord(**memory_data)
                for memory_key, memory_data in raw_data.items()
            }
        except json.JSONDecodeError:
            self.memories = {}
        except OSError:
            self.memories = {}

    def _save(self) -> None:
        """
        Writes the current cache memory to the JSON file.
        Automatically creates any missing parent directories if needed.
        """
        self.memories_file.parent.mkdir(parents=True, exist_ok=True)

        raw_data = {
            memory_key: memory.to_dict() for memory_key, memory in self.memories.items()
        }

        with self.memories_file.open("w", encoding="utf-8") as m:
            json.dump(raw_data, m, indent=2)

    def remember(self, key: str, fact: str) -> MemoryRecord | None:
        """
        Creates a new memory record, saves it to disk, and returns the record.

        Args:
            key (str): The unique identifier/summary for this memory.
            fact (str): The detailed information to remember.

        Returns:
            MemoryRecord | None: The created record, or None if the key already exists.
        """
        if key in self.memories:
            return None

        record = MemoryRecord(key, fact, datetime.now(UTC).isoformat())
        self.memories[key] = record

        self._save()
        return record

    def forget(self, key: str) -> bool:
        """
        Removes a specific memory by its key and updates the storage file.

        Args:
            key (str): The unique identifier of the memory to delete.

        Returns:
            bool: True if the memory was successfully deleted, False if it didn't exist.
        """
        try:
            self.memories.pop(key)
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
        for record in self.memories.values():
            if clean_query in record.key.lower() or clean_query in record.fact.lower():
                all_memories.append(record)

        return all_memories

    def get_memory_context(self) -> str:
        """
        Searches for all the saved context to hand to the llm

        Returns:
            str: All the context saved separated by a line separator ("\n"), or "No memories saved yet" if the memory data is empty.
        """
        if not self.memories:
            return "No memories saved yet"

        all_contexts: list[str] = []
        for record in self.memories.values():
            all_contexts.append(f"[{record.key}]: {record.fact}")

        return "\n".join(all_contexts)
