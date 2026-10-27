# python functions / tools available in the harness
from pathlib import Path

from .registry import ToolRegistry

# Global registry instance to hold all registered tools
registry = ToolRegistry()


# o decorador aplica a funçao seguinte
# ex : registry.register(read_file) => registo da funcao read_file !!!
@registry.register
def read_file(path: str) -> str:
    """
    Reads contents of a text file in the local workspace.

    Args:
        path (str): The path to the text file.

    Returns:
        str: The contents of the file, or an error message if the file does not exist.
    """
    file_path = Path(path)
    if not file_path.exists():
        return f"Error: File '{path}' does not exist."
    return file_path.read_text(encoding="utf-8")


@registry.register
def write_file(path: str, content: str) -> str:
    """
    Writes text in a text file in the local workspace.

    Args:
        path (str): The path to the text file.
        content (str): The text to write to the file.

    Returns:
        str: A success or error message.
    """
    file_path = Path(path)
    file_path.write_text(content, encoding="utf-8")
    return f"Success: File '{path}' written successfully."
