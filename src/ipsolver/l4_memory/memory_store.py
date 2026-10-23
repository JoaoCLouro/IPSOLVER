import json
from datetime import UTC, datetime
from pathlib import Path

from src.ipsolver.l4_memory.memory_record import MemoryRecord


class MemoryStore:
    def __init__(self, path_to_file: str = "data/memory.json"):
        self.memories_file = Path(path_to_file)
        self.memories: dict[str, MemoryRecord] = {}
        self.load()

    def load(self) -> None:
        if not self.memories_file.exists():
            return

        try:
            with self.memories_file.open("r", encoding="utf-8") as m:
                raw_data: dict[str, dict] = json.load(m)

            self.memories = {
                memory_key: MemoryRecord(**memory_data)
                for memory_key, memory_data in raw_data.items()
            }
        except (json.JSONDecodeError, OSError):
            self.memories = {}

    def save(self) -> None:
        # Ensure the "data/" folder exists before writing to "data/memory.json"
        self.memories_file.parent.mkdir(parents=True, exist_ok=True)

        raw_data = {
            memory_key: memory.to_dict() for memory_key, memory in self.memories.items()
        }

        with self.memories_file.open("w", encoding="utf-8") as m:
            json.dump(raw_data, m, indent=2)

        # Returns None if there is already a memory saved under the selected key
        def remember(self, key: str, fact: str) -> MemoryRecord | None:
            if key in self.memories:
                return None

            record = MemoryRecord(key, fact, datetime.now(UTC).isoformat())
            self.memories[key] = record

            self.save()
            return record

        def forget(self, key: str) -> bool:
            try:
                self.memories.pop(key)
                self.save()
                return True
            except KeyError:
                return False

        # List of memories where the query is in either a key or a value
        def recall(self, query: str) -> list[MemoryRecord]:
            clean_query = query.strip().lower()

            all_memories: list[MemoryRecord] = []
            for record in self.memories.values():
                if clean_query in record.key.lower() or clean_query in record.fact.lower():
                    all_memories.append(record)

            return all_memories
