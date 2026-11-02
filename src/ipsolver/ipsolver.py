import os.path
import re
import sys
from enum import Enum
from pathlib import Path

from ipsolver.defaults import OLLAMA_LOCAL_URL, SANDBOX_LOCAL_URL
from ipsolver.l1_connection_shell import provider
from ipsolver.l1_connection_shell.provider import Provider, SandBox
from ipsolver.l1_connection_shell.sandbox import await_connections
from ipsolver.l2_tools import repl
from ipsolver.l2_tools.agentloop import AgentLoop
from ipsolver.l2_tools.implementations import registry

LOCAL_ALIASES = provider.LOCAL_ALIASES
CLOUD_ALIASES: set[str] = getattr(provider, "CLOUD_ALIASES", {"cloud"})


DEFAULT_CONFIG_PATH = "config"  # Temporary default config path, can be changed later

# Define the path to the .env file relative to the README.md file
ENV_PATH = os.path.join(os.path.dirname("README.md"), ".env")


class Mode(Enum):
    LOCAL = "local"
    CLOUD = "cloud"


class RunInfo:
    def __init__(self, mode: Mode, config_path: str):
        self.mode = mode
        self.config_path = config_path

    def path_exists(self) -> bool:
        return self.config_path != ""

    def __str__(self):
        return str(self.mode)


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
    run_info = parse_args(sys.argv[1:])
    if not run_info.path_exists():
        print("No config path provided. Defaulting to {}.")
        run_info.config_path = DEFAULT_CONFIG_PATH

    if not os.path.exists(run_info.config_path):
        print(
            f"Config file not found at {run_info.config_path}. Defaulting to {DEFAULT_CONFIG_PATH}."
        )
        run_info.config_path = DEFAULT_CONFIG_PATH

    read_config(run_info.config_path)

    agentloop = AgentLoop(
        client=Provider(str(run_info.mode)),
        sandbox=SandBox(),
        registry=registry,
        max_tokens=int(os.getenv("MAX_TOKENS", str(8192))) or 8192,
    )
    repl.run_repl(agentloop)


def parse_args(args: list[str]) -> RunInfo:
    """
    Parse command line arguments to determine the mode (local or cloud) and the configuration file path.

    Arguments:
        args -- List of command line arguments (excluding the script name)

    Returns:
        RunInfo -- An object containing the mode and configuration file path
    """
    if len(args) < 1:
        print(
            "Usage: python ipsolver.py <local|cloud [path_to_config_file] > [options]"
        )
        sys.exit(1)

    mode = Mode.LOCAL  # default mode
    if args[0] in CLOUD_ALIASES:
        mode = Mode.LOCAL if args[0] in LOCAL_ALIASES else Mode.CLOUD

    config_path = args[1] if len(args) > 1 else ""
    return RunInfo(mode, config_path)


def read_config(config_path: str):
    """
    Read the configuration file and write its contents to the .env file.

    Arguments:
        config_path -- The path to the configuration file
    """

    with open(config_path, "r") as f:
        config_data = f.read()

    with open(ENV_PATH, "w") as f:
        for line in config_data.splitlines():
            # Process each line of the configuration file as needed
            line = line.strip().split("#")[0]
            if line and validate_line(line):  # Only write non-empty lines
                key, value = line.split("=")
                key = key.capitalize()
                os.environ[key] = value  # Set the environment variable
                f.write(f"{key}={value}\n")  # Write the processed line back to the file

    # Sets the OLLAMA_LOCAL_URL and SANDBOX_LOCAL_URL environment variables
    os.environ["OLLAMA_LOCAL_URL"] = OLLAMA_LOCAL_URL
    os.environ["SANDBOX_LOCAL_URL"] = SANDBOX_LOCAL_URL

    print("Configuration loaded successfully.")


def validate_line(line: str) -> bool:
    """
    Validate a line from the configuration file.

    Arguments:
        line -- A line from the configuration file

    Returns:
        bool -- True if the line is valid, False otherwise
    """

    return bool(re.match(r"^[A-Za-z0-9_]+=[A-Za-z0-9_]+$", line))


if __name__ == "__main__":
    main()
