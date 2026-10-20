# converts python functions to OLLAMA JSON schema format

# from pydantic import BaseModel
# nota: pode-se usar pydantic para fazer isto automaticamente
# https://docs.ollama.com/capabilities/structured-outputs#python-2
# implementaçao manual z

import inspect
from collections.abc import Callable
from typing import get_type_hints

TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


# extracts name, docstring + parameters of a python func and returns a dictionary of JSON Ollama Schema
def func_to_schema(func: Callable) -> dict:
    func_name = func.__name__
    func_doc = inspect.getdoc(func) or ""

    # mapping of parameters
    func_parameters = inspect.signature(func).parameters
    type_hints = get_type_hints(func)

    properties = {}
    required = []

    for param_name, param in func_parameters.items():
        if param_name == "self":
            continue

        # obtain python type, default str
        py_type = type_hints.get(param_name, str)
        json_type = TYPE_MAP.get(py_type, "string")

        properties[param_name] = {"type": json_type}

        # required parameters
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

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
