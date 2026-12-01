#!/usr/bin/env bash
# Builds the images and opens an interactive harness session.
# Usage: ./runner.sh [run [MODE]|build|logs|down|export]
#   run [MODE]  build and open a session. MODE selects the provider and is one
#               of the aliases in provider.py: local, ollama, cloud or openrouter.
#               If omitted, falls back to MODE in the environment / .env (default: local).
#   build       build the images without running
#   logs        follow the logs of all containers
#   down        stop the stack (the model and workspace volumes are kept)
#   export      export the sandbox workspace on the host and push to remote
# No argument means `run`.

# Exit on error(e), treat unset variables as errors(u), and fail on pipeline errors(o pipefail)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"  # so the compose file, .env and config/ resolve

die() { echo "runner.sh: $*" >&2; exit 1; } # Print an error message and exit
usage() { die "usage: $0 [run [local|ollama|cloud|openrouter]|build|logs|down|export]"; }   # Print usage and exit

command -v docker >/dev/null || die "docker is not installed or not on the PATH"
docker info >/dev/null 2>&1 || die "cannot reach the Docker daemon (is it running, and are you in the docker group?)"
docker compose version >/dev/null 2>&1 || die "the Docker Compose v2 plugin is missing"

compose=(docker compose --profile app)

# default command => run with UI (without forcing a MODE so Settings/.env decides)
if [[ "${1:-}" == -* ]]; then
  set -- "run" "$@"
fi

command="${1:-run}"

# Only `run` takes a second argument (unless extra flags are passed)
if [ "$#" -gt 3 ] || { [ "$#" -gt 2 ] && [ "$command" != "run" ]; }; then
  usage
fi

case "$command" in
  run)
    case "${2:-}" in
      local|ollama|cloud|openrouter|LOCAL|OLLAMA|CLOUD|OPENROUTER)
        mode="$2"
        shift 2 || true
        ;;
      -*|'')
        # If second arg is a flag or omitted, use host MODE if set, otherwise leave empty for Settings/.env
        mode="${MODE:-}"
        shift 1 || true
        ;;
      *) die "unknown MODE '${2:-}' (expected local, ollama, cloud or openrouter)" ;;
    esac

    case "$(printf '%s' "$mode" | tr '[:upper:]' '[:lower:]')" in
      local|ollama)      mode="local" ;;
      cloud|openrouter)  mode="cloud" ;;
      "")                mode="" ;;
      *) die "unknown MODE '$mode' (expected local, ollama, cloud or openrouter)" ;;
    esac

    # Only inject -e MODE if explicitly provided; otherwise let container env / .env / Settings default handle it
    env_args=()
    if [ -n "$mode" ]; then
      echo "runner.sh: MODE=$mode" >&2
      env_args=(-e MODE="$mode")
    else
      echo "runner.sh: MODE not specified (delegating to .env / Settings)" >&2
    fi

    "${compose[@]}" build sandbox app
    # `run` attaches the terminal to the harness. Compose starts
    # ollama, the puller and the sandbox first, in depends_on order.
    if [ -t 0 ]; then
      exec "${compose[@]}" run --rm "${env_args[@]}" app harness "$@"
    else
      exec "${compose[@]}" run --rm -T "${env_args[@]}" app harness "$@"  # no terminal, for example in a pipe or CI
    fi
    ;;
  build)  "${compose[@]}" build sandbox app ;; # build the images without running
  logs)   exec "${compose[@]}" logs -f ;;      # follow the logs of all containers
  down)   exec "${compose[@]}" down ;;         # volumes (models and workspace) are kept
  export)
    if command -v uv >/dev/null 2>&1; then
      exec uv run python3 "$(pwd)/push-workspace.py"
    fi
    exec python3 "$(pwd)/push-workspace.py"
    ;;
  *)      usage ;;
esac
