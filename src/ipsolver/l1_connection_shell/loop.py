# talks to the "provider" class / L1, checks if OLLAMA wants to run a tools, redirects to registry
# WIP______
import json
import os

from ipsolver.l1_connection_shell.provider import Message, Provider, QueryResult

from ..l2_tools.implementations import (
    registry,  # registry global ja com tools registadas
)

# env variables w fallback
PROVIDER_TYPE = os.getenv("PROVIDER_TYPE", "ollama_local")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
CHAT_ENDPOINT = os.getenv("OLLAMA_CHAT_ENDPOINT", "/api/chat")


# https://docs.ollama.com/capabilities/streaming
# https://docs.ollama.com/capabilities/tool-calling
# https://github.com/ollama/ollama/blob/main/docs/api.md

# INITIALIZING REGISTER _________
# registry = ToolRegistry() NOT NEEDED DELETE THIS LATER

# LIST OF AVAILABLE TOOLS
tool_schemas = registry.get_schemas()

# INITIALIZING PROVIDER _________
provider = Provider(PROVIDER_TYPE)

print(f"--- INITIATED {OLLAMA_MODEL} MODEL IN ({PROVIDER_TYPE}) MODE ---\n")
print("WRITE quit TO EXIT\n")

# TEMPORARY MEMORY "STATE" _________
messages_history = [
    # {"role": "user", "content": "diz olá de volta :) olá ollama!!!"} -- MENSAGEM EXEMPLO
]


# TODO: refactor to only wrap the message under a payload and point to the message to answer
# SEND MESSAGE TO MODEL
# NEEDS HISTORY
def send_message(messages_history: list[Message]) -> QueryResult:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages_history,
        "tools": tool_schemas,
        "stream": False,
    }
    return provider.query(CHAT_ENDPOINT, json.dumps(payload))


# OUTER CHAT LOOP => input inicial de pedido
while True:
    try:
        user_input = input("\nUser > ").strip()
    except KeyboardInterrupt, EOFError:
        print("\nBye!")
        break

    if not user_input:
        continue  # salta o resto do loop e volta ao inicio

    if user_input.lower() in ("quit", "exit"):
        print("Bye!")
        break

    user_message = {"role": "user", "content": user_input}
    messages_history.append(user_message)

    # INNER CHAT LOOP => actual pedido e resolucao
    while True:
        sent_query = send_message(messages_history)
        unwrapped_query = sent_query.unwrap()

        # nota_ este unwrap tem de ir buscar uma resposta mais nested
        # print("FULL MODEL RESPONSE: \n")
        # print(str(unwrapped_query))

        data = json.loads(unwrapped_query)  # converter string num dicionario python

        print("\n \n MODEL RESPONSE: \n")
        print(data["message"]["content"])

        # TODO
        break

        # parse de resultados
        # adicionar llm message na history
        # verificar tool calls ? correr registry execute && anexar message + role: tool : correr normalmente
        # stream looooop by sara bonnici
