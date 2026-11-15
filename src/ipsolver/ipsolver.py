import os.path
import sys
from enum import Enum

from ipsolver.defaults import OLLAMA_LOCAL_URL, SANDBOX_LOCAL_URL
from ipsolver.l1_connection_shell import provider
from ipsolver.l1_connection_shell.provider import Provider, ProviderType, SandBox
from ipsolver.l1_connection_shell.sandbox import await_connections
from ipsolver.l2_tools.implementations import registry
from ipsolver.l3_loops import repl
from ipsolver.l3_loops.agentloop import AgentLoop

LOCAL_ALIASES = provider.LOCAL_ALIASES
CLOUD_ALIASES: set[str] = getattr(provider, "CLOUD_ALIASES", {"cloud"})

# Define the path to the .env file relative to the README.md file
ENV_PATH = os.path.join(os.path.dirname("README.md"), ".env")


class Mode(Enum):
    LOCAL = "local"
    CLOUD = "cloud"


def main():
    """
    Main function to run the IPSolver application.
    Has the only purpose of calling the service provided in the args.
    """
    mode = sys.argv[1] if len(sys.argv) > 1 else ""

    if mode == "harness":
        _run_harness()
    elif mode == "sandbox":
        await_connections()
    else:
        sys.exit("usage: ipsolver [harness|sandbox] [path_to_config_file]")


def _run_harness() -> None:
    """
    Main function to run the IPSolver Harness service.

    Runs the harness service based on the provided settings file.
    If no settings file path is provided, it defaults to a predefined path and ENV variables.

    ENV VARIABLES REQUIRED:
    - OLLAMA_LOCAL_URL: The URL for the local Ollama server.
    - SANDBOX_LOCAL_URL: The URL for the local Sandbox server.
    - MAX_TOKENS: The maximum number of tokens for the agent loop (default is 8192).
    - CONTEXT_LENGTH: The context length for the agent loop (default is 16384).
    - MODE: The mode of operation (local or cloud).

    """

    _load_envvars()

    type = (
        ProviderType.OLLAMA
        if os.getenv("MODE", "local").lower() == "local"
        else ProviderType.OPENROUTER
    )

    agentloop = AgentLoop(
        client=Provider(type, model=os.getenv("OLLAMA_MODEL", "qwen3:4b")),
        sandbox=SandBox(),
        registry=registry,
    )
    repl.run_repl(agentloop)


def _load_envvars() -> None:
    """
    Load environment variables from the provided configuration file.
    Path given is already checked to exist before calling this function.

    Arguments:
        path (Path): The path to the configuration file.

    Returns:
        None
    """

    mode_str = os.getenv("mode", "local").lower()
    if mode_str not in [Mode.LOCAL.value, Mode.CLOUD.value]:
        mode_str = "local"  # Default to local if invalid mode is provided
    ollama_url = os.getenv("ollama_url", OLLAMA_LOCAL_URL)
    if ollama_url == "":
        ollama_url = OLLAMA_LOCAL_URL
    sandbox_url = os.getenv("sandbox_url", SANDBOX_LOCAL_URL)
    if sandbox_url == "":
        sandbox_url = SANDBOX_LOCAL_URL
    context_length = os.getenv("context_length", "16384")
    max_tokens = os.getenv("max_tokens", "8192")

    os.environ["MODE"] = mode_str
    os.environ["OLLAMA_LOCAL_URL"] = ollama_url
    os.environ["SANDBOX_LOCAL_URL"] = sandbox_url
    os.environ["CONTEXT_LENGTH"] = str(context_length)
    os.environ["MAX_TOKENS"] = str(max_tokens if int(max_tokens) >= 8192 else 8192)


if __name__ == "__main__":
    main()
