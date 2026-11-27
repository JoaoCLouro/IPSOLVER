"""Tools for executing shell commands within the workspace."""

import os
import signal
import subprocess
from typing import Annotated

from pydantic import Field

from ipsolver.defaults import WORKSPACE_PATH

from ...defaults import ToolType
from ._registry import registry


@registry.register(ToolType.COMMAND)
def run_command(
    command: Annotated[str, Field(description="The shell command to execute.")],
    timeout: Annotated[
        int, Field(description="The maximum time in seconds to wait. Default is 60.")
    ] = 60,
) -> str:
    """Runs a shell command inside the workspace and returns the output and its exit code."""
    if not command.strip():
        raise ValueError("Empty command provided.")

    if timeout > 600:
        print("Timeout is too large! Setting it to 600 seconds.")
        timeout = 600
    elif timeout <= 0:
        print("Timeout is too small! Setting it to 60 seconds.")
        timeout = 60

    proc = subprocess.Popen(
        ["bash", "-c", command],
        cwd=WORKSPACE_PATH,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )

    try:
        output, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise TimeoutError(f"Command '{command}' timed out after {timeout} seconds.")
    return f"Exit Code: {proc.returncode}\nOutput:\n{output}"
