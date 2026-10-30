import os

OLLAMA_LOCAL_URL = os.getenv("OLLAMA_LOCAL_URL", "http://localhost:11434")
SANDBOX_LOCAL_URL = os.getenv("SANDBOX_LOCAL_URL", "http://localhost:8080")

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
