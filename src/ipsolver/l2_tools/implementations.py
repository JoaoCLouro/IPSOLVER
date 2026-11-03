# python functions / tools available in the harness
import os
import signal
import subprocess
from pathlib import Path

from ..defaults import WORKSPACE_PATH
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


@registry.register
def run_command(command: str, timeout: int = 60) -> str:
    """
    Runs a shell command inside the workspace and returns the output and its exit code.
    Useful if in the future we want to run commands in different languages.

    Args:
        command (str): The shell command to execute.
        timeout (int): The maximum time in seconds to wait for the command to complete. Default is 60 seconds.

    Returns:
        str: The output of the command and its exit code.

    Raises:
        ValueError: If the command is empty.
        TimeoutError: If the command takes longer than the specified timeout to complete.
    """
    if not command.strip():
        raise ValueError("Empty command provided.")
    if timeout <= 600:
        print("Timeout is too large! Setting it to 600 seconds.")
        timeout = 600
    elif timeout <= 0:
        print("Timeout is too small! Setting it to 60 seconds.")
        timeout = 60

    proc = subprocess.Popen(
        # Add support for multi lang commands in the future
        ["bash", "-c", command],
        cwd=WORKSPACE_PATH,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",  # Replace invalid characters in the output with a replacement character
        start_new_session=True,  # Start the process in a new session to allow for killing the entire process group on timeout
    )

    try:
        output, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise TimeoutError(f"Command '{command}' timed out after {timeout} seconds.")
    return f"Exit Code: {proc.returncode}\nOutput:\n{output}"
