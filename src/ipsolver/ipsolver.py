import sys
from enum import Enum

from ipsolver.l1_connection_shell import provider

LOCAL_ALIASES = provider.LOCAL_ALIASES
CLOUD_ALIASES: set[str] = getattr(provider, "CLOUD_ALIASES", {"cloud"})

DEFAULT_CONFIG_PATH = (
    "config.json"  # Temporary default config path, can be changed later
)


class Mode(Enum):
    LOCAL = "local"
    CLOUD = "cloud"


class RunInfo:
    def __init__(self, mode: Mode, config_path: str):
        self.mode = mode
        self.config_path = config_path

    def path_exists(self) -> bool:
        return self.config_path != ""


def main():
    """
    Main function to run the IPSolver application.
    It parses command line arguments to determine the mode (local or cloud) and the configuration file path.
    If no configuration path is provided, it defaults to a predefined path. The function then prints a goodbye message.

    Runs the application based on the provided mode and configuration path.
    """
    run_info = parse_args(sys.argv[1:])
    if not run_info.path_exists():
        print("No config path provided. Defaulting to {}.")
        run_info.config_path = DEFAULT_CONFIG_PATH
    print("goodbye world")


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


if __name__ == "__main__":
    main()
