import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from ipsolver.l4_memory.memory_store import DuplicateEntryError, MemoryStore
from ipsolver.l4_memory.models import TRANSCRIPT_ADAPTER, MemoryRecord


def test_record_serialization_preserves_file_format():
    record = MemoryRecord(
        title="Project", fact="Python", created_at="2026-11-09T12:00:00+00:00"
    )
    assert record.model_dump(by_alias=True, exclude_none=True) == {
        "title": "Project",
        "data": "Python",
        "created_at": "2026-11-09T12:00:00+00:00",
    }
    with pytest.raises(ValidationError):
        record.title = "Changed"


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "{}",
        '[{"role":"user"}]',
        '[{"role":"user","content":123}]',
        '[{"role":null,"content":"Hello"}]',
        '[{"role":"user","content":"Hello","unexpected":true}]',
    ],
)
def test_invalid_transcripts_are_rejected(payload):
    with pytest.raises(ValidationError):
        TRANSCRIPT_ADAPTER.validate_json(payload)


@pytest.mark.parametrize("role", ["user", 7869, "7869"])
def test_transcript_round_trip_preserves_role_and_unicode(role):
    payload = json.dumps([{"role": role, "content": "Olá, André!"}])
    transcript = TRANSCRIPT_ADAPTER.validate_json(payload)
    assert json.loads(TRANSCRIPT_ADAPTER.dump_json(transcript)) == json.loads(payload)


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "[]",
        '{"Project":{"title":"Project","data":123,"created_at":"now"}}',
        '{"7":{"title":"Project","messages":[],"started_at":"now"}}',
    ],
)
def test_invalid_memory_files_raise_without_modifying_file(tmp_path: Path, payload):
    path = tmp_path / "memory.json"
    path.write_text(payload)
    with pytest.raises(ValidationError):
        MemoryStore(str(path))
    assert path.read_text() == payload
    assert not path.with_name("memory.json.corrupt").exists()


def test_duplicate_record_titles_are_rejected(tmp_path: Path):
    path = tmp_path / "memory.json"
    record = {"title": "Same", "data": "Python", "created_at": "now"}
    path.write_text(json.dumps({"one": record, "two": record}))
    with pytest.raises(DuplicateEntryError):
        MemoryStore(str(path))
