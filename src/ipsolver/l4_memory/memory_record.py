from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryRecord:
    key: str
    fact: str
    created_at: str

    def to_dict(self) -> dict[str, str]:
        return {"key": self.key, "fact": self.fact, "created_at": self.created_at}
