import logging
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
from ipsolver.settings import Settings
from ipsolver.ui.cli import IPSolver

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
    try:
        Settings(_env_file=ENV_PATH)
    except ValueError as e:
        print(f"Error initializing settings: {e}")
        sys.exit(1)

    args = sys.argv[1:]
    mode = ""
    if args and args[0] in ("harness", "sandbox"):
        mode = args[0]
        flags = set(args[1:])
    else:
        # default to harness if first arg is a flag or empty
        mode = "harness"
        flags = set(args)

    debug_mode = "--debug" in flags
    logging.basicConfig(
        level=logging.DEBUG if debug_mode else logging.WARNING,
        stream=sys.stderr,
    )

    # this is for these libraries to be silent unless critial bugs appeared
    # can be removed, --debug mode will be + bloated but with + info
    if debug_mode:
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)
    else:
        logging.getLogger("ipsolver.l1_connection_shell.provider").setLevel(
            logging.ERROR
        )

    try:
        Settings(_env_file=ENV_PATH)
    except ValueError as e:
        print(f"Error initializing settings: {e}")
        sys.exit(1)

    args = sys.argv[1:]
    mode = ""
    if args and args[0] in ("harness", "sandbox"):
        mode = args[0]
        flags = set(args[1:])
    else:
        # default to harness if first arg is a flag or empty
        mode = "harness"
        flags = set(args)

    debug_mode = "--debug" in flags
    logging.basicConfig(
        level=logging.DEBUG if debug_mode else logging.WARNING,
        stream=sys.stderr,
    )

    # this is for these libraries to be silent unless critial bugs appeared
    # can be removed, --debug mode will be + bloated but with + info
    if debug_mode:
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)

    try:
        Settings(_env_file=ENV_PATH)
    except ValueError as e:
        print(f"Error initializing settings: {e}")
        sys.exit(1)

    args = sys.argv[1:]
    mode = ""
    if args and args[0] in ("harness", "sandbox"):
        mode = args[0]
        flags = set(args[1:])
    else:
        # default to harness if first arg is a flag or empty
        mode = "harness"
        flags = set(args)

    debug_mode = "--debug" in flags
    logging.basicConfig(
        level=logging.DEBUG if debug_mode else logging.WARNING,
        stream=sys.stderr,
    )

    # this is for these libraries to be silent unless critial bugs appeared
    # can be removed, --debug mode will be + bloated but with + info
    if debug_mode:
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)
    else:
        logging.getLogger("ipsolver.l1_connection_shell.provider").setLevel(
            logging.ERROR
        )

    if mode == "harness":
        no_ui = (
            "--no-ui" in flags
            or "--debug" in flags
            or not (sys.stdin.isatty() and sys.stdout.isatty())
        )
        if no_ui:
            _run_harness()
        else:
            IPSolver().run()
    elif mode == "sandbox":
        await_connections()
    else:
        sys.exit(
            "usage: ipsolver [harness [--no-ui|--debug ] |sandbox] [path_to_config_file]"
        )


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
    # print("MODE =", os.getenv("MODE"), "| KEY set:", bool(os.getenv("OPENROUTER_API_KEY")))

    if os.getenv("MODE", "local").lower() == "local":
        ptype = ProviderType.OLLAMA
        pmodel = os.getenv("OLLAMA_MODEL", "qwen3:4b")
    elif os.getenv("MODE", "local").lower() == "cloud":
        ptype = ProviderType.OPENROUTER
        pmodel = os.getenv("OPENROUTER_MODEL", "baidu/ernie-5.5-flash-preview:free")
    else:  # .env is badly configured => default is ollama
        ptype = ProviderType.OLLAMA
        pmodel = os.getenv("OLLAMA_MODEL", "qwen3:4b")

    agentloop = AgentLoop(
        client=Provider(ptype, model=pmodel),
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

    mode_str = os.getenv("MODE", "local").lower()

    if mode_str not in [Mode.LOCAL.value, Mode.CLOUD.value]:
        mode_str = "local"  # Default to local if invalid mode is provided

    if mode_str == Mode.CLOUD.value and not os.getenv("OPENROUTER_API_KEY"):
        sys.exit("MODE=cloud requires OPENROUTER_API_KEY in your .env")

    ollama_url = os.getenv("OLLAMA_LOCAL_URL", OLLAMA_LOCAL_URL)

    if ollama_url == "":
        ollama_url = OLLAMA_LOCAL_URL

    sandbox_url = os.getenv("SANDBOX_LOCAL_URL", SANDBOX_LOCAL_URL)

    if sandbox_url == "":
        sandbox_url = SANDBOX_LOCAL_URL

    context_length = os.getenv("CONTEXT_LENGTH", "16384")
    max_tokens = os.getenv("MAX_TOKENS", "8192")

    os.environ["MODE"] = mode_str
    os.environ["OLLAMA_LOCAL_URL"] = ollama_url
    os.environ["SANDBOX_LOCAL_URL"] = sandbox_url
    os.environ["CONTEXT_LENGTH"] = str(context_length)
    os.environ["MAX_TOKENS"] = str(max_tokens if int(max_tokens) >= 8192 else 8192)


if __name__ == "__main__":
    main()
