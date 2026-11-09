**This is a project for the Software Engineering Methods (Práticas de Engenharia de Software) curricular unit.**

The present readme contains all relevant information. Additional helper documents can be found in /docs.

# Environments Relations

## **Existing containers**

In the current stage of this project there are 3 main containers:

* **`Harness`**: The main container the user interacts with;
* **`Ollama`**: The container where the Ollama server is being run on;
* **`SandBox`**: The working environment for the harness to test and execute commands;

The following sections explain each container a bit deeper.

## **Architectural Decisions**

The project currently uses a "mixed approach" regarding the usage of pydantic as a library,
opting to use it for strict schema validation. Critical architectural parts of the layers are kept
dependency-free, directly answering to the assignment.

---

### Harness

Application container running the core services.
Communicates with the [Sandbox](#sandbox) on port 8080.
Communicates with the [Ollama](#ollama) on port 11434.

Handles the prompts by the user, forwarding them formatted to the LLM interface in use.
Receives the following response by the LLM and decides what to do:

- call tools on arguments;
- re-messages the LLM (on faults);
- sends the message to the user (if final);

---

### Ollama

The LLM server.
Answers to the requests sent by the [Harness](#harness) and returns a response Message (see [Messages](#messages) section)

Ollama API Docs:

* [ollama's official page](https://ollama.com/)
* [ollama's python lib](https://github.com/ollama/ollama-python)
* [ollama's GitHub page](https://github.com/ollama/ollama)
* [ollama's tool calling rules](https://docs.ollama.com/capabilities/tool-calling)

---

### Sandbox

An isolated runtime environment for the agent, separated from the host.
Receives POST and GET requests to execute commands or return info about itself, respectively.

The sandbox is served through as soon as its container is built and stops before destruction. This operations are managed through a `ThreadingHTTPServer` class via a `signal` to shutdown.
While serving, uses a `BaseHTTPRequestHandler` sub-class to handle and parse Http messages and dispatch them to an executer that runs the predetermined registries on separate threads to easily detect and kill faulty processes.
After an execution, the handler class returns a [Message](#messages) containing the result and the status of the exit of the given function with the given parameters execution. This message is then parsed and sent to the LLM interface.

---

## **Messages**

The messaging format is preset between the [Harness](#harness) and the each LLM interface (see [Ollama](#ollama)), but the messaging standard between the harness and the [Sandbox](#sandbox) was set by the group.

All `Messages` here described assume the usage of the message class with each key field values attributed to the respective attribute field on the constructor.

### Harness -> Ollama

Messages between the Harness and the Ollama local server are standardized under this specific structure:

```python
{
    "role": "assistant",
    "content": request/prompt text,
    "tool_calls": [ # optional, only present if the model requests a tool call
        {
            "function": {
                "name": "tool_name",
                "arguments": {"arg1": "value1", "arg2": "value2"}
            }
        }
    ]
}
```

### Ollama -> Harness

Messages between the Ollama local server and the Harness assume the standard [ChatResponse](https://github.com/ollama/ollama-python) structure and are then wrapped around a `query` method under the `Provider` class on the `provider.py` file for simpler handling of messaging/querying the LLM interface of choice.

### Harness -> Sandbox

Messages between the Harness and the Sandbox are not standardized outside of this project by any other constraint factors (such as a library like ollama) so the group accorded on the following format, for similarity with ollama's and for ease of building and parsing with libs like [pydantic](https://pydantic.dev/docs/validation/latest/api/pydantic/base_model/):

```python
{
    "HTTP Method (i.e. POST)",
    "url (i.e. execute),"
    {
        "name": "Tool name"'
        "arguments": "Function arguments",
    },
    "Headers (i.e. Content-type = /application-json)"
}
```


### Sandbox -> Harness

This messaging structure followed the same approach and decision behind the previous section. AS it requires some more fields and was by nature a result of an operation that could fail, we decided that it should be send wrapped around one of our costume types: a `QueryResult` type that could be unwrapped using an `unwrap` method or an `unwrap_or_else` method in case the result is an `QueryError` type:

```python
    class QueryResult(
        result: str,
        error: int,
        reason: str,
        role: MessageRole = MessageRole.SYSTEM,
        tool_calls: tuple[ToolCall, ...] = (),
        thinking: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        finish_reason: str = "",
    ):
        self.err = QueryError(error, reason) if error != HTTPStatus.OK.value else None
        self.result = (
            Message(role, result, tool_calls=tool_calls) if self.err is None else None
        )
        self.thinking = thinking
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.finish_reason = finish_reason
```

---

## **Interaction Loops**

The main interaction is divided in two loops AN [REPL](#repl) (Read-Eval Print Loop) and an [Agent Loop](#agent-loop).
The direct communication is managed through the repl and actual reasoning and LLM interaction is done on the agentloop.
Separating concerns this way enables to run multiple agentloops at the same time while not stopping execution on any new chat start. It also enables more secure communication with all the internal messaging hidden through this layer of abstraction.

The following sections go a bit deeper on each of this loops responsibilities and implementation details.

### REPL

The REPL reads user input, calls the agent loop, and prints its response. Enter
`exit` or `quit`, or send EOF or Ctrl+C, to end the session. It also loads saved
conversation context at startup and saves the current session on exit.

### Agent Loop

To be continued

---

## **Conversation Memory**

Conversation memory uses the JSON-backed `MemoryStore` through `src/ipsolver/l4_memory/conversation_memory.py`. The [REPL](#repl) manages persistence across sessions:

- validates and saves message roles and content on exit under a Gemini-generated title, used as the dictionary key;
- loads valid conversations at startup, newest first, as historical reference for the model;
- limits loaded text to 6,000 characters and excludes it from subsequent saves to avoid copying old conversations;
- ignores empty sessions and reports file-writing errors.

Pydantic models in `src/ipsolver/l4_memory/models.py` validate records and transcripts with strict field types and reject unexpected fields. Records contain `title`, `data` (the Python `fact` field), `created_at`, and an optional `session_id` identifying conversations. Saves use a temporary file and atomic replacement; invalid files raise validation errors without being modified. No legacy-format conversion is performed.

Memory is stored in `data/memory.json`, relative to the working directory. In Docker, this resolves to `/data/data/memory.json` in the persistent `harness-data` volume.

Title generation uses LiteLLM with `gemini/gemini-3.5-flash-lite` (this is yet to be changed)

The character limit is not a token limit. Semantic search, summarization, tool-call replay, and periodic checkpoints are not implemented; forced termination can lose the current session.

Run the memory tests:

```bash
uv run pytest tests/test_conversation_memory.py tests/test_memory.py tests/test_memory_models.py -v
```

---

# Techstack and Notes

- [uv package manager](https://docs.astral.sh/uv/)
    * **ALL CLI COMMANDS REQUIRE `uv` TO `run` THEM**

```bash
uv sync # install all dependencies
```

- This project uses the default python linting rules of [Ruff](https://docs.astral.sh/ruff/)

```bash
ruff check   # Lint all files in the current directory.
ruff format  # Format all files in the current directory.
```
- Activating pre-commit hooks is available (run once on setup)

```bash
uv sync
uv run pre-commit install
```

Any commit fails if the pre-commit hooks fail.

**Run pre-commit in all files:**

```bash
pre-commit run --all-files
```

## Quick Setup

### Docker

```bash
docker compose up -d # starts local environment (Ollama, Sandbox, and App)
curl http://localhost:{LOCALPORT}/api/tags # verify locally if Ollama is working

uv run pytest -v # tests

uv run scripts/runner.sh # run main loop

docker compose down # stop environment
```

# CI

Github Actions is setup to run **.ci-pre-commit.yml** , which (presently) runs the exact same pre-commit hooks set up in **.pre-commit-config.yaml**. As these hooks can be manually bypassed, this serves as a way to enforce these same rules on the main branch, garanteeing its code quality. It also makes the development process more transparent.

# Original task / Enunciado (PT):

Desenvolver uma harness reutilizável para apoiar a criação e evolução de projetos de software. A solução deve permitir configurar novos projetos e automatizar práticas de engenharia de software. Em particular, a harness deve apoiar um agente de desenvolvimento, tal como Cursor, Claude, Codex ou OpenCode. O enunciado é deliberadamente aberto: cada grupo deve definir o seu contexto, arquitetura e tecnologias, justificando as escolhas.

O caráter open-ended é intencional: permite explorar problemas, ferramentas e arquiteturas diferentes, comparar alternativas e tomar decisões de engenharia fundamentadas. Mais do que seguir uma receita única, pretende-se que cada grupo construa uma solução coerente com o seu contexto e seja capaz de explicar os compromissos assumidos.

### Requisitos

- configuração de novos projetos;
- ambiente de execução reproduzível e isolado, através de uma sandbox, contentor ou máquina virtual;
- gestão de código-fonte e processo de desenvolvimento rastreável;
- automatização de build, dependências, testes e validação de qualidade;
- integração contínua e, quando aplicável, entrega/deployment contínuo;
- análise estática, regras de qualidade e mecanismos de diagnóstico;
- documentação de utilização, arquitetura, limitações e decisões técnicas.

---

João Louro

André Silva

Margarida Grilo
