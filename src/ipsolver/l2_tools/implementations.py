# python functions / tools available in the harness
from pathlib import Path

from .registry import ToolRegistry

# instancia global de registry com todas as tools e os seus schemas
registry = ToolRegistry()


# o decorador aplica a funçao seguinte
# ex : registry.register(read_file) => registo da funcao read_file !!!
@registry.register
def read_file(path: str) -> str:
    """Reads contents of a text file in the local workspace."""  # docstring
    file_path = Path(path)
    if not file_path.exists():
        return f"Error: File '{path}' does not exist."
    return file_path.read_text(encoding="utf-8")


@registry.register
def write_file(path: str, content: str) -> str:
    """Writes text in a text file in the local workspace."""
    file_path = Path(path)
    file_path.write_text(content, encoding="utf-8")
    return f"Success: File '{path}' written successfully."
