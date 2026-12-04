import inspect
from collections.abc import Callable

from pydantic import create_model


def func_to_schema(func: Callable[..., object]) -> dict[str, object]:
    """
    Extracts name, docstring + parameters of a python func and returns a dictionary
    of JSON schema using Pydantic's dynamic model creation.
    """
    func_name = func.__name__
    func_doc = inspect.getdoc(func) or ""

    sig = inspect.signature(func)
    fields = {}

    for name, param in sig.parameters.items():
        if name == "self":
            continue

        # Map type annotation (fallback to str if missing)
        annotation = (
            param.annotation if param.annotation != inspect.Parameter.empty else str
        )

        # Map default value (use Ellipsis `...` to mark as required in Pydantic)
        default = param.default if param.default != inspect.Parameter.empty else ...

        fields[name] = (annotation, default)

    # Dynamically generate a Pydantic BaseModel for the parameters
    model_name = f"{func_name.title().replace('_', '')}Parameters"
    ParamModel = create_model(model_name, **fields)  # type: ignore
    parameters = ParamModel.model_json_schema()
    # Pydantic's auto-generated "title" fields add JSON token overhead without aiding tool calls.
    parameters.pop("title", None)
    for prop in parameters.get("properties", {}).values():
        if isinstance(prop, dict):
            prop.pop("title", None)
    # Keep the schema shape consistent for tools with no required arguments.
    parameters.setdefault("required", [])

    return {
        "type": "function",
        "function": {
            "name": func_name,
            "description": func_doc,
            "parameters": parameters,
        },
    }
