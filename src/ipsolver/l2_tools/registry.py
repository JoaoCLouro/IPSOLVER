from collections.abc import Callable
from typing import TypeVar

from ..defaults import ToolType
from .schema import func_to_schema

"""
About:
This module provides a registry for tools and their corresponding OLLAMA JSON schemas.
It allows for the registration of functions, retrieval of their schemas,
and execution of the registered functions with specified arguments.
Stores tools, hands schemas to loop, runs them when requested.
"""

F = TypeVar("F", bound=Callable[..., object])


class ToolExecutionError(Exception):
    """
    Custom exception for errors during tool execution.

    Attributes:
        message (str): The error message associated with the exception.
    """

    def __init__(self, message: str):
        super().__init__(message)

    def get_message(self) -> str:
        """
        Returns the error message associated with the exception.

        Returns:
            str: The error message.
        """
        return str(self)


class ToolExecutionSuccess:
    """
    Custom exception for successful tool execution.

    Attributes:
        result (str): The result of the successful tool execution.
    """

    def __init__(self, message: str):
        self.result = message

    def get_result(self) -> str:
        """
        Returns the result of the successful tool execution.

        Returns:
            str: The result of the tool execution.
        """
        return self.result


class ToolExecutionResult:
    """
    Class to encapsulate the result of a tool execution.

    Attributes:
        success (bool): Indicates whether the tool execution was successful.
        result (str): The result of the tool execution or an error message.

    API:
        - is_success(): Returns whether the tool execution was successful.
        - unwrap(): Returns the result of the tool execution, unwrapping the success or error message.
        - unwrap_else(default): Returns the result of the tool execution if successful, otherwise executes a given function.
    """

    def __init__(self, success: bool, result: str):
        self.success = success
        self.result: ToolExecutionSuccess | ToolExecutionError = (
            ToolExecutionSuccess(result) if success else ToolExecutionError(result)
        )

    def is_success(self) -> bool:
        """
        Returns whether the tool execution was successful.

        Returns:
            bool: True if successful, False otherwise.
        """
        return self.success

    def unwrap(self) -> str:
        """
        Returns the result of the tool execution, unwrapping the success or error message.

        Returns:
            str: The result of the tool execution.
        """
        if isinstance(self.result, ToolExecutionSuccess):
            return self.result.get_result()
        raise self.result

    def unwrap_else(self, default: Callable[[], str]) -> str:
        """
        Returns the result of the tool execution if successful, otherwise executes a given function.

        Args:
            default (Callable[[], str]): The default function to execute if the execution was not successful.

        Returns:
            str: The result of the tool execution or the default function.
        """
        if isinstance(self.result, ToolExecutionSuccess):
            return self.result.get_result()
        return default()


class ToolRegistry:
    """
    Tools functions and respective ollama schemas registry that allows for the registration of functions, retrieval of their schemas,
    and execution of the registered functions with specified arguments.

    """

    def __init__(self) -> None:
        # Dict to map function names to the registered functions and their corresponding schemas
        self._functions: dict[str, Callable[..., object]] = {}
        self._schemas_quick_lookup: dict[ToolType, list[dict[str, object]]] = {
            tool_type: [] for tool_type in ToolType
        }
        self._schemas: list[dict[str, object]] = []

    def get(self, name: str) -> Callable[..., object] | None:
        """
        Retrieves a registered function by its name.

        Args:
            name (str): The name of the registered function.

        Returns:
            Callable[..., object] | None: The registered function if found, otherwise None.
        """
        return self._functions.get(name) or None

    def register(self, tool_type: ToolType) -> Callable[[F], F]:
        """
        Register a function under a tool type and generate its OLLAMA JSON schema.

        Use as ``@registry.register(ToolType.FILES)``. The decorated function is
        returned unchanged, so its signature and identity are preserved.

        Args:
            tool_type: The tool type the function belongs to.

        Returns:
            A decorator that registers the function and returns it.

        Raises:
            TypeError: If the provided tool type is not valid.
            ValueError: If a function with the same name is already registered.
        """
        if tool_type not in ToolType or not tool_type:
            raise TypeError(f"Invalid tool type: {tool_type}")

        def decorator(func: F) -> F:
            # Validates the schema name is not already registered for the given tool type
            if any(
                func.__name__ == schema["function"]["name"]  # type: ignore[index]  # pyright: ignore[reportUnknownArgumentType]
                for schema in self._schemas
            ):
                raise ValueError(f"Function '{func.__name__}' is already registered.")
            schema = func_to_schema(func)
            self._functions[func.__name__] = func  # key func name, value func
            # Add the schema to the quick lookup dictionary for the given tool type
            self._schemas_quick_lookup[tool_type].append(schema)
            self._schemas.append(schema)
            return func

        return decorator

    def get_schemas(self) -> list[dict[str, object]]:
        """
        Returns the list of registered OLLAMA JSON schemas.\

        Returns:
            list[dict[str, object]]: A list of dictionaries representing the JSON schemas of the registered functions.
        """
        return self._schemas

    def get_schemas_for_tool_type(self, tool_type: ToolType) -> list[dict[str, object]]:
        """
        Returns the list of registered OLLAMA JSON schemas for a specific tool type.

        Args:
            tool_type (ToolType): The tool type for which to retrieve the schemas.

        Returns:
            list[dict[str, object]]: A list of dictionaries representing the JSON schemas of the registered functions for the specified tool type.
        """
        return self._schemas_quick_lookup.get(tool_type, [])

    def execute(self, name: str, arguments: dict[str, str]) -> ToolExecutionResult:
        """
        Executes a registered function with the specified arguments.

        Args:
            name (str): Name of the registered function to be executed.
            arguments (dict[str, str]): A dictionary of arguments to be passed to the function.

        Returns:
            ToolExecutionResult: The result of the function execution.
        """
        if name not in self._functions:
            return ToolExecutionResult(
                False, f"Error: Function '{name}' is not registered."
            )

        func = self._functions[name]

        try:
            # Dictionary unpacking to call the function with the provided arguments
            result = func(**arguments)
            return ToolExecutionResult(True, str(result))
        except TypeError as e:
            return ToolExecutionResult(
                False, f"Error: Invalid arguments for '{name}': {e}"
            )
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
        ) as e:
            return ToolExecutionResult(False, f"Error executing '{name}': {e}")
