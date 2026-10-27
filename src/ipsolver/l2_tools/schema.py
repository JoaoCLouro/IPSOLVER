import inspect
from collections.abc import Callable
from typing import get_type_hints

# from pydantic import BaseModel


"""
ABOUT:
Converts python functions to OLLAMA JSON schema format.

---
NOTE: pode-se usar pydantic para fazer isto automaticamente
https://docs.ollama.com/capabilities/structured-outputs#python-2
---

The current version is a manual implementation.
"""


# mapping of python types to JSON schema types
TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def func_to_schema(func: Callable[..., object]) -> dict[str, object]:
    """
    Extracts name, docstring + parameters of a python func and returns a dictionary of JSON Ollama Schema

    Args:
        func (Callable[..., object]): The python function to be converted to JSON schema.

    Returns:
        dict[str, object]: A dictionary representing the JSON schema of the function.
    """

    # obtain function name and docstring
    func_name = func.__name__
    func_doc = inspect.getdoc(func) or ""

    # mapping of parameters and their types
    func_parameters = inspect.signature(func).parameters
    type_hints = get_type_hints(func)

    # build JSON schema for parameters
    properties: dict[str, dict[str, str]] = {}
    required: list[str] = []

    # iterate over parameters and build JSON schema
    for param_name, param in func_parameters.items():
        # skip 'self' parameter for methods
        if param_name == "self":
            continue

        # obtain python type, default str
        py_type = type_hints.get(param_name, str)
        json_type = TYPE_MAP.get(py_type, "string")

        properties[param_name] = {"type": json_type}

        # if parameter has no default value, add to required list
        if param.default is inspect.Parameter.empty:
            required.append(param_name)
    # return the JSON schema
    return {
        "type": "function",
        "function": {
            "name": func_name,
            "description": func_doc,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }
