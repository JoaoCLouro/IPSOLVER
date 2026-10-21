# stores tools, hands schemas to loop, runs them when requested
from collections.abc import Callable

from .schema import func_to_schema


# registo de funções de tools e os seus OLLAMA JSON schemas (usados para executa las)
class ToolRegistry:
    def __init__(self) -> None:
        self._functions: dict[
            str, Callable
        ] = {}  # mapeamento de strings com a funçao correspondente para funcionalidade
        self._schemas: list[dict] = []  # esquemas de cada funcionalidade

    # registo de uma funcao e geracao de esquema
    def register(self, func: Callable) -> Callable:
        schema = func_to_schema(func)
        self._functions[func.__name__] = func  # key func name, value func
        self._schemas.append(schema)
        return func

    def get_schemas(self) -> list[dict]:
        return self._schemas

    # executa a funcao pedida
    # name - nome da tool que o LLM quer correr; arguments - parametros;
    def execute(self, name: str, arguments: dict[str, str]) -> str:
        if name not in self._functions:
            return f"Error: Tool '{name}' not found."

        func = self._functions[name]

        try:
            result = func(
                **arguments
            )  # unpacking do dicionario para funcao + arguments ex: {"a": 5, "b": 3} => func(a=5, b=3)
            return str(result)
        except TypeError as e:
            return f"Error: Invalid arguments for '{name}': {e}"
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
        ) as e:  # exception geral ruff nope
            return f"Error executing '{name}': {e}"
