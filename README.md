**This is a project for the Software Engineering Methods (Práticas de Engenharia de Software) curricular unit.**

The present readme contains all relevant information. Additional helper documents can be found in /docs.

# Environments Relations

## Existing containers

In the current stage of this project there are 3 main containers:

* **`Harness`**: The main container the user interacts with;
* **`Ollama`**: The container where the Ollama server is being run on;
* **`SandBox`**: The working environment for the harness to test and execute commands;

The following sections explain a each container a bit deeper.

---

### Harness

This application.

---

### Ollama

The LLM server.

Ollama API Docs:

- https://github.com/ollama/ollama/blob/main/docs/api.md (Old)
- https://docs.ollama.com/api/openai-compatibility#/v1/chat/completions (New)

---

### Sandbox

An isolated runtime environment for the agent, separated from the host.

---

## Motives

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

PYTHONPATH=src python3 -m ipsolver.l2_tools.loop # run main loop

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
