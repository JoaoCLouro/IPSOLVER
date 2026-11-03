import os
from pathlib import Path

OLLAMA_LOCAL_URL = os.getenv("OLLAMA_LOCAL_URL", "http://ollama:11434")
SANDBOX_LOCAL_URL = os.getenv("SANDBOX_LOCAL_URL", "http://localhost:8080")
OLLAMA_MODEL = "qwen2.5:3b"

# mapping of python types to JSON schema types
TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

WORKSPACE_PATH = os.getenv("WORKSPACE_PATH", "/workspace")

ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()),
    Path(os.environ.get("IPSOLVER_ROOT", Path.cwd())),
)
