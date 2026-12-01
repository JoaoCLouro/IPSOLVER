# **IPSOLVER**

This is a project for the Software Engineering Methods (Práticas de Engenharia de Software) curricular unit.
To quicky set it up in your local machine, refer to [Quick Setup](#quick-setup). All documentation including the structure of the project, architetural decisions, and other relevant notes are available below, as well as the original assignment.

![Python](https://img.shields.io/badge/python-%233670A0.svg?style=for-the-badge&logo=python&logoColor=ffdd54)
![uv](https://img.shields.io/badge/uv-%23DE5FE9.svg?style=for-the-badge&logo=uv&logoColor=white)
![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=for-the-badge&logo=docker&logoColor=white)

---

## **Installation**

### Quick Setup

This is a reference for the quick setup of the project. See the below sections for details on each step.
Please garantee you have docker installed in your machine.

```bash
git clone https://www.github.com/JoaoCLouro/IPSOLVER # clone this repo
cd IPSOLVER
uv sync # install all needed dependencies

# -- create and activate venv (optional if you use the above command)
uv run python3 -m venv ipsolver
source ipsolver/bin/activate
# --

./runner.sh # handles the docker containers and starts the project
```

### Installing from GitHub

You can install the project going directly to the this project [GITHUB PAGE](https://www.github.com/JoaoCLouro/IPSOLVER) and downloading the source code or by cloning the repo with:

```bash
git clone https://www.github.com/JoaoCLouro/IPSOLVER
```

### Dependency fetching

You'll need to download and sync the required dependencies with the specified in the project.
For the `uv` package manager (highly recommended due to its speed compared to other options) you can use:

```bash
# For runtime only dependencies
uv sync --no-dev
# For all dependencies
uv sync
```

If you are using `pip` or any other package manager you might need to look at the projects `pyproject.toml` file and manually install all dependencies (another pro of using uv).

You'll also need to download NLTK in your local environment:
```bash
uv run python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```
See details about this in [Conversation Memory](#conversation-memory)

### Virtual Environment

With the source code on your machine you still need a place where the code is run in isolation and specific dependency versions might be installed. For this effect activate the python virtual environment with:

```bash
# For MacOS and Linux
python3 -m venv ipsolver
source ipsolver/bin/activate

# For Windows (not recommended due to Microsoft's major spyware a.k.a Windows, being required)
python -m venv ipsolver
C:\Users\Your_Name> ipsolver\Scripts\activate
```

The current implementation also requires you to download `nltk` datasets for title generations:

```bash
uv run python -c "import nltk; nltk.download('punkt_tab')"
```

### Installing through releases

You can also install the project using the `releases` tab on [GitHub](https://www.github.com/JoaoCLouro/IPSOLVER/releases)

In this way you only need to download the release and all the dependencies come already pre-backed into it, so no more work needed!

### Docker automation

In this project, a `runner.sh` file is available and it automates the building of the docker files and calling of the project modes and containers as well as serving ollama and running the actual program.
Available args for the this files execution are the following:

* `./runner.sh`: Default value. Builds all containers and starts the interactive Textual TUI (`IPSolver`).
* `./runner.sh --no-ui` (or `--debug`): Runs the project in classic terminal REPL debug mode.
* `./runner.sh run`: Default value (run is not required if this mode in intended). Builds all the containers and runs the harness loops.
* `./runner.sh run [MODE]`: Builds and opens a session with a specific mode (e.g., `local`, `cloud`), with optional flags like `--no-ui`.
* `./runner.sh logs`: Outputs a report on the containers usage (similar to docker logs)
* `./runner.sh down`: Stops the containers keeping their volumes and the models pulled to Ollama (if the case)
* `./runner.sh build`: Simply build all containers without serving the application
* `./runner.sh export`: Exports the sandbox workspace and pushes its git repo to remote
* `docker volume rm ipsolver_ollama`: Delete the ollama volute in case of a corrupted run

`docker` or `compose` commands can be used have a better view of whats being build/done inside each container

**Mode selection:**

* [no-mode]: Defaults to the value in your `.env` file or `local` if none found.
* `ollama` or `local`: uses a local container running ollama with a specified model via `OLLAMA_MODEL` env var or `qwen3:1.7b` as default.
* `openrouter` or `cloud`: uses api calls to openrouter to communicate with a `OPENROUTER_LOCAL` defined in your `.env` or `baidu/ernie-5.5-flash-preview:free` as default.

While in the loop you can prompt the Interface to get an answer back, you can also enter `exit` or `quit` to leave the application caching your session into memory.

### Harness Mediated Workspace Export & Push

To export the current state of the isolated sandbox workspace and push it directly to a remote repository via the harness, you can use the `push-workspace.py` script. You can also use the `./runner.sh export`command.

Make sure your `.env` file (or environment variables) has `GIT_REMOTE_URL` set (and optionally `GIT_PASSWORD` if authenticating via HTTPS token), then run:

```bash
uv run python3 push-workspace.py
```

This script will:
1. Safely copy the `sandbox` container workspace volume next to the `IPSOLVER` directory.
2. Configure the remote origin URL securely (injecting `GIT_PASSWORD` temporarily if provided).
3. Push the active branch to your remote repository without persisting credentials in your local `.git/config`.

We chose this approach due to its simplicity: the model can configure a git repository, create and modify files and all that is required, and then the user can manually trigger this "bundle" so that the working directory in the sandbox ("workspace") is exported and the the entire commit history is pushed to the configured remote origin.

### ENV VARs

An `.env` file can be set to override some configurations in the background:

* You can redefine both the sandbox and ollama url defining your own `SANDBOX_LOCAL_URL` and `OLLAMA_LOCAL_URL`.
* You can also define the max `context` allowed defining your own `CONTEXT_LENGTH` as well as `token usage` per request with `MAX_TOKENS`.
* To define the models you want to use with ollama you can set a `OLLAMA_MODEL` var if the model exists it will be downloaded and used

For `git` actions you can also set your a `GIT_AUTHOR_NAME` to be used as the local git user and a `GIT_AUTHOR_EMAIL` for the local git email as well as a `GIT_PASSWORD` matching your credentials or access token.  Make sure this is loaded in an env file so your access token doesn't get leaked.

* `MODE` selects the LLM backend: `local` (Ollama, default) or `cloud` (OpenRouter). This is at the moment particularly important to the UI as it queries directly according to the selected mode. The helper *runner.sh* script bypasses this currently / defaults to local.

* For `cloud` mode to work please set `OPENROUTER_API_KEY` and optionally `OPENROUTER_MODEL` (an OpenRouter model slug such as `deepseek/deepseek-v4-flash`). The model must support
tool calling, and free (`:free`) slugs may be retired without notice.

**Example .ENV :**

```bash
OLLAMA_MODEL=qwen3:1.7b
MAX_TOKENS=16384
CONTEXT_LENGTH=16384
MAX_RAM=10
MODE=cloud

OPENROUTER_API_KEY=
OPENROUTER_MODEL= # free slug check https://openrouter.ai/collections/free-models
OPENROUTER_URL=https://openrouter.ai/api/v1
GIT_AUTHOR_NAME=IPSolver_Harness
GIT_AUTHOR_EMAIL=
GIT_COMMITTER_NAME=IPSolver_Harness
GIT_COMMITTER_EMAIL=
GIT_PASSWORD= # an old github token works best
GIT_REMOTE_URL=

OLLAMA_LOCAL_URL=http://ollama:11434
SANDBOX_LOCAL_URL=http://sandbox:8080
OLLAMA_HOST=http://ollama:11434

OLLAMA_KEEP_ALIVE=1
OLLAMA_NUM_PARALLEL=1
OLLAMA_MAX_LOADED_MODELS=1

ENABLE_LLMLINGUA=1
```


`LLMLingua` has also been introduced as an optional dependency. To enable this feature you just have to set a variable `ENABLE_LLMLINGUA` to `1`. Be mindful that enabling this feature might require a more powerful machine as it uses small modules to reduce prompt size and will also increase build sizes

---

## Architectural Decisions & Project Structure

- The project currently uses a "mixed approach" regarding the usage of pydantic as a library, opting to use it for strict schemas and  environment variables validation. Critical architectural parts of the layers are kept dependency-free, directly answering to the assignment.

- OpenRouter is used as an optional cloud provider. In `cloud` mode the LLM is hosted in this external service, so there is no model container. Isolation is however still preserved in the sandbox, which contains all tool execution, and in the harness, the orchestrator of this entire process. As in local mode, the Sandbox workspace only leaves the container when the user explicitly exports it. **As such, some trade offs to this mode would be model availability, needing networks access and an API key.**

### Existing containers

In the current stage of this project there are 3 main containers:

* **`Harness`**: The main container the user interacts with;
* **`Ollama`**: The container where the Ollama server is being run on;
* **`SandBox`**: The working environment for the harness to test and execute commands;

The following sections explain each container a bit deeper.

#### Harness

Application container running the core services.
Communicates with the [Sandbox](#sandbox) on port 8080.
In local mode, communicates with the [Ollama](#ollama) on port 11434.
In cloud mode, it calls OpenRouter's `/chat/completions` endpoint over HTTPS (out of the container).

Handles the prompts by the user, forwarding them formatted to the LLM interface in use.
Receives the following response by the LLM and decides what to do:

- call tools on arguments;
- re-messages the LLM (on faults);
- sends the message to the user (if final);

---

#### Ollama

The LLM server.
Answers to the requests sent by the [Harness](#harness) and returns a response Message (see [Messages](#messages) section)

Ollama API Docs:

* [ollama's official page](https://ollama.com/)
* [ollama's python lib](https://github.com/ollama/ollama-python)
* [ollama's GitHub page](https://github.com/ollama/ollama)
* [ollama's tool calling rules](https://docs.ollama.com/capabilities/tool-calling)

#### Cloud Mode

A cloud mode can also be used through [OpenRouter](https://openrouter.ai/). Please set your **MODE** ENV var to **cloud**! You can try this mode with the helper script:

```bash
./runner.sh run cloud
```

More information can be found at the [ENV VARs](#env-vars) section.

OpenRouter API Docs:

* [OpenRouter's API](https://openrouter.ai/docs/api_reference/overview)
* [OpenRouter's tool calling rules](https://openrouter.ai/docs/guides/features/tool-calling)
* [OpenRouter's free AI models list](https://openrouter.ai/collections/free-models)

Usage of free models can be deactivated at any time! Be mindful of this as well as rate limiting. **The selected model can be changed in the ENV vars.**"

---

#### Sandbox

An isolated runtime environment for the agent, separated from the host.
Receives POST and GET requests to execute commands or return info about itself, respectively.

The sandbox is served through as soon as its container is built and stops before destruction. This operations are managed through a `ThreadingHTTPServer` class via a `signal` to shutdown.
While serving, uses a `BaseHTTPRequestHandler` sub-class to handle and parse Http messages and dispatch them to an executer that runs the predetermined registries on separate threads to easily detect and kill faulty processes.
After an execution, the handler class returns a [Message](#messages) containing the result and the status of the exit of the given function with the given parameters execution. This message is then parsed and sent to the LLM interface.

---

### Messages

The messaging format is preset between the [Harness](#harness) and the each LLM interface (see [Ollama](#ollama)), but the messaging standard between the harness and the [Sandbox](#sandbox) was set by the group.

All `Messages` here described assume the usage of the message class with each key field values attributed to the respective attribute field on the constructor.

#### Harness -> Ollama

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

#### Ollama -> Harness

Messages between the Ollama local server and the Harness assume the standard [ChatResponse](https://github.com/ollama/ollama-python) structure and are then wrapped around a `query` method under the `Provider` class on the `provider.py` file for simpler handling of messaging/querying the LLM interface of choice.

#### Harness <-> OpenRouter

OpenRouter uses the OpenAI-style chat completions format. Compared to Ollama, tool calls carry an `id`,
`arguments` is a JSON string, and tool results are sent as `role: "tool"` messages with a `tool_call_id`.
The `Provider` converts to and from this format (`ToolCall.id` holds the call id).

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


#### Sandbox -> Harness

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

### Interaction Loops

The main interaction is divided in two loops AN [REPL](#repl) (Read-Eval Print Loop) and an [Agent Loop](#agent-loop).
The direct communication is managed through the repl and actual reasoning and LLM interaction is done on the agentloop.
Separating concerns this way enables to run multiple agentloops at the same time while not stopping execution on any new chat start. It also enables more secure communication with all the internal messaging hidden through this layer of abstraction.

The following sections go a bit deeper on each of this loops responsibilities and implementation details.

#### REPL

Main loop used to bridge the human interaction with the LLM interface and agent loop.
Standard REPL, uses the agent loop to interact with the LLM Provider passing it a formatted input from the user.
Standard exit keywords such as `exit` or `quit` are available, or EOF or Ctrl+C, to end the session. It can also load saved conversation context at startup and saves the current session on exit into specific chat handlers.

#### Agent Loop

Main way to interact with the harness, is the middle man between the sandbox and the LLM interface in use.
It receives the formatted prompt from the user and loop over querying the LLM for a final output. When no more tool calls are required and the LLM signals a `finish reason` to `exit loop` retrieves the final message output to the repl.

---

### Conversation Memory

Conversation memory uses the JSON-backed `MemoryStore` through `src/ipsolver/l4_memory/conversation_memory.py`. The [REPL](#repl) manages persistence across sessions:

- validates and saves message roles and content on exit under a generated title, used as the dictionary key;
- loads valid conversations at startup, newest first, as historical reference for the model;
- limits loaded text to 6,000 characters and excludes it from subsequent saves to avoid copying old conversations;
- ignores empty sessions and reports file-writing errors.

Pydantic models in `src/ipsolver/l4_memory/models.py` validate records and transcripts with strict field types and reject unexpected fields. Records contain `title`, `data` (the Python `fact` field), `created_at`, and an optional `session_id` identifying conversations. Saves use a temporary file and atomic replacement; invalid files raise validation errors without being modified. No legacy-format conversion is performed.

Memory is stored in `data/memory.json`, relative to the working directory. In Docker, this resolves to `/data/data/memory.json` in the persistent `harness-data` volume.

Title generation uses [sumy](https://miso-belica.github.io/sumy/), which uses [NLTK](https://www.nltk.org/index.html) for tokenisation and applies a summarization algorithm. Currently the pre-built Lex Rank algorithm is being used as it is appropriate for relatively short, prompt-like text.
See [this link](https://www.geeksforgeeks.org/nlp/mastering-text-summarization-with-sumy-a-python-library-overview/) for example implementations.

The character limit is not a token limit. Semantic search, summarization, tool-call replay, and periodic checkpoints are not implemented; forced termination can lose the current session.

Run the memory tests:

```bash
uv run pytest tests/test_conversation_memory.py tests/test_memory.py tests/test_memory_models.py -v
```

### Creating projects and writing tests

Ask the harness to create a project, then ask it to test a specific behaviour. For example, send these two prompts in the same session:

1. `Create a JavaScript project named cart-demo in the cart-demo folder.`
2. `Read cart-demo/src/index.js and write a test named greeting that checks the exact string returned by greet().`

The first request maps to `setup_project(language="javascript", name="cart-demo", path="cart-demo")`. It creates `cart-demo/package.json` and `cart-demo/src/index.js`. For the second request, the model reads the implementation, writes the imports and assertion, and passes the complete source to `write_project_test`. The tool places it at `cart-demo/test/greeting.test.js`. With Node and npm available, run `npm test` from `cart-demo/` to verify the assertion.

#### Setting up a project

`setup_project(language, name="app", path=".", component="all")` writes files into the sandbox. **`name` sets the package or artifact name. `path` sets the project root.** Omitting `path` uses the workspace itself. The tool creates the source and test directories beneath that root. For a starter name, use lowercase letters and digits, starting with a letter, with optional hyphens or underscores between groups.

| `component` | Files created | When to use it |
|---|---|---|
| `all` (default) | Language starter, pre-commit configuration and GitHub Actions workflow | Start a repository with local and CI checks |
| `template` | Manifest, starter source, test directory and language-specific `.gitignore` | Create the layout independently of CI |
| `pre-commit` | `.pre-commit-config.yaml` | Add common checks to an existing repository. This mode accepts an omitted language |
| `ci` | `.github/workflows/ci.yml` and the pre-commit configuration it uses | Add automation to a project that already has its own source |

The contents come from version-controlled files packaged with IPSolver. Each language folder mirrors the output tree and uses ordinary filenames such as `pom.xml`. The tool substitutes `__PROJECT_NAME__` in the file contents. For Python it also replaces the `__module__` directory with an importable name, so distribution `cart-demo` gets package `src/cart_demo/`. This makes the scaffold reproducible offline and lets a maintainer change a dependency or starter file directly. Dotfiles and extensionless files are included, so even an empty test directory survives a Git checkout through its `.gitkeep`. [Starter templates](src/ipsolver/l2_tools/implementations/project_templates)

#### Why these three languages?

Java, Python and JavaScript exercise three different build and test conventions. Supporting one working stack per language gives the harness a concrete layout and discovery command to verify for each. Furthermore, these 3 languages are some of (if not) the ones that have the largest amount of training data for LLMs, therefore it is more likely to get all of its contents right. The table shows what happens when the model asks for a test named `shopping_cart`.

| Starter | Why this stack | Generated test path | Run from the generated project root |
|---|---|---|---|
| Java 21, Maven | Maven defines separate source and test trees. The starter POM supplies JUnit Jupiter for assertions and Surefire for test discovery during the build. | `src/test/java/com/example/ShoppingCartTest.java` | `mvn verify` |
| Python 3.12+, setuptools | Python is the harness's own language. A `pyproject.toml` and `src/` layout exercise package installation, while the standard-library `unittest` runner discovers tests by filename. | `tests/test_shopping_cart.py` | `python -m pip install .`, then `python -m unittest discover -s tests` |
| JavaScript, Node.js and npm | ES modules and `package.json` cover the Node package model. The starter's `npm test` script uses the built-in `node:test` runner, keeping the starter free of test dependencies. | `test/shopping_cart.test.js` | `npm test` (CI uses Node 22) |

#### Writing and running a test

`write_project_test(language, name, content, path=".")` takes a test subject such as `shopping_cart` and the **complete, nonblank test source**. Start the subject with a letter and use letters, digits or underscores between groups. The tool derives the directory, extension and discovery name shown above. For Java, the model should declare `package com.example;` and use the corresponding class name, here `ShoppingCartTest`. Both tools accept `js`, `node`, `node.js`, `nodejs` and `npm` as aliases for `javascript`.

The assertion depends on the behaviour being tested, so the model supplies that part. Encoding discovery rules in the tool prevents a plausible test from being silently skipped because the model chose the wrong filename. Both tools register under `ToolType.PROJECT` using the existing registry decorator, so the harness can offer them together for project and test requests. Both check workspace boundaries, create missing parents and report which files they created or kept. An existing POM or test keeps its contents on a retry. Intentional edits can use the file tools. [Tool implementations](src/ipsolver/l2_tools/implementations/project.py)

Writing a test and running it are separate operations. A successful write confirms the file location. The runner determines whether the test is discovered and passes. Generation requires only the harness. Execution requires the corresponding toolchain and dependencies in the environment running the command. For an older Java project, check its POM for JUnit and Surefire because setup preserves existing manifests.

#### Checks in generated repositories

The shared pre-commit configuration trims trailing whitespace, fixes final newlines, validates YAML and checks for private keys, merge-conflict markers and large files. Sharing this configuration across languages gives local contributors and CI the same baseline. In a local Git checkout with pre-commit installed, run `pre-commit install` once to enable the commit hook, or `pre-commit run --all-files` for an explicit check. IPSolver's sandbox Git tools bypass local hooks.

Set `path` to the intended Git repository root so GitHub discovers `.github/workflows/ci.yml`. The generated workflow runs pre-commit on all tracked files on pushes and pull requests, then runs the language-specific build or test steps. A shared workflow keeps the checks consistent while allowing Maven, Python and npm to use their own commands. [Workflow template](src/ipsolver/l2_tools/implementations/project_templates/ci.yml) · [Language-specific steps](src/ipsolver/l2_tools/implementations/project_templates/ci)

---

## Useful Commands & Extra Notes

**Project package manager:**
- [uv package manager](https://docs.astral.sh/uv/)
**ALL CLI COMMANDS REQUIRE `uv` TO `run` THEM**

```bash
uv sync # install all dependencies
```

### Tests

```bash
uv run pytest -v # runs all tests
```

### Linting & pre-commit rules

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
uv run pre-commit run --all-files
```

### Docker Cheatset


```bash
docker compose up -d # starts local environment (Ollama, Sandbox, and App)
curl http://localhost:{LOCALPORT}/api/tags # verify locally if Ollama is working
docker compose down # stop environment
```

## CI

Github Actions is setup to run **.ci-pre-commit.yml** , which (presently) runs the exact same pre-commit hooks set up in **.pre-commit-config.yaml**. As these hooks can be manually bypassed, this serves as a way to enforce these same rules on the main branch, guaranteeing its code quality. It also makes the development process more transparent.

[Dependabot](https://github.com/dependabot) is also set up to update dependencies automatically in a weekly basis.

## Original task / Enunciado (PT):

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

## Authors

- João Louro ([@JoaoCLouro](https://github.com/JoaoCLouro))
- André Silva ([@aliien15](https://github.com/aliien15))
- Margarida Grilo ([@SebilleK](https://github.com/SebilleK))
