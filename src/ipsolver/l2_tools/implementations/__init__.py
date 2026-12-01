"""
Register purpose-specific tools and expose the shared registry.

Importing this package loads the built-in tools for both the harness and
sandbox. Tool modules import _registry directly to avoid circular imports.
"""

from . import git as git
from . import memory_tools as memory_tools
from ._registry import registry as registry
from .commands import run_command as run_command
from .files import read_file as read_file
from .files import write_file as write_file
from .project import setup_project as setup_project
from .project import write_project_test as write_project_test
