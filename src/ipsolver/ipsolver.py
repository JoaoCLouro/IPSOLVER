import os.path
import sys
import tomllib
from enum import Enum
from pathlib import Path

from ipsolver.defaults import OLLAMA_LOCAL_URL, SANDBOX_LOCAL_URL
from ipsolver.l1_connection_shell import provider
from ipsolver.l1_connection_shell.provider import Provider, ProviderType, SandBox
from ipsolver.l1_connection_shell.sandbox import await_connections
from ipsolver.l2_tools.implementations import registry
from ipsolver.l3_loops import repl
from ipsolver.l3_loops.agentloop import AgentLoop

LOCAL_ALIASES = provider.LOCAL_ALIASES
CLOUD_ALIASES: set[str] = getattr(provider, "CLOUD_ALIASES", {"cloud"})


DEFAULT_CONFIG_PATH = "config"  # Temporary default config path, can be changed later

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
        run_harness(
            Path(sys.argv[2]) if len(sys.argv) > 2 else Path(DEFAULT_CONFIG_PATH)
        )
    elif mode == "sandbox":
        await_connections()
    else:
        sys.exit("usage: ipsolver [harness|sandbox] [path_to_config_file]")


def run_harness(settings: Path) -> None:
    """
    Main function to run the IPSolver Harness service.
    Requires a settings file path to be provided as a command line argument.

    Runs the harness service based on the provided settings file.
    If no settings file path is provided, it defaults to a predefined path and ENV variables.

    ENV VARIABLES REQUIRED:
    - OLLAMA_LOCAL_URL: The URL for the local Ollama server.
    - SANDBOX_LOCAL_URL: The URL for the local Sandbox server.
    - MAX_TOKENS: The maximum number of tokens for the agent loop (default is 8192).
    - MODE: The mode of operation (local or cloud).

    """

    if not settings.exists():
        print(
            f"Config file not found at {settings}. Defaulting to {DEFAULT_CONFIG_PATH}."
        )
        settings = Path(DEFAULT_CONFIG_PATH)

    load_envvars(settings)

    type = (
        ProviderType.OLLAMA
        if os.getenv("MODE", "local").lower() == "local"
        else ProviderType.OPENROUTER
    )

    agentloop = AgentLoop(
        client=Provider(type, model=os.getenv("OLLAMA_MODEL", "qwen3:4b")),
        sandbox=SandBox(),
        registry=registry,
        max_tokens=int(os.getenv("MAX_TOKENS", str(8192))) or 8192,
    )
    repl.run_repl(agentloop)


def load_envvars(path: Path) -> None:
    """
    Load environment variables from the provided configuration file.
    Path given is already checked to exist before calling this function.

    Arguments:
        path (Path): The path to the configuration file.

    Returns:
        None
    """
    with open(path, "rb") as f:
        config_data = tomllib.load(f)

    mode_str = config_data.get("mode", "local").lower()
    if mode_str not in [Mode.LOCAL.value, Mode.CLOUD.value]:
        mode_str = "local"  # Default to local if invalid mode is provided
    ollama_url = config_data.get("ollama_url", OLLAMA_LOCAL_URL)
    if ollama_url == "":
        ollama_url = OLLAMA_LOCAL_URL
    sandbox_url = config_data.get("sandbox_url", SANDBOX_LOCAL_URL)
    if sandbox_url == "":
        sandbox_url = SANDBOX_LOCAL_URL
    max_tokens = config_data.get("max_tokens", 8192)

    os.environ["MODE"] = mode_str
    os.environ["OLLAMA_LOCAL_URL"] = ollama_url
    os.environ["SANDBOX_LOCAL_URL"] = sandbox_url
    os.environ["MAX_TOKENS"] = str(max_tokens)
    os.environ["OLLAMA_MODEL"] = config_data.get(
        "model", "qwen3:4b"
    ) or config_data.get("ollama_model", "qwen3:4b")  # Default model if not specified


if __name__ == "__main__":
    main()
