#!/usr/bin/env bash
# Builds the images and opens an interactive harness session.
# Usage: ./runner.sh [run [MODE]|build|logs|down|export]
#   run [MODE]  build and open a session. MODE selects the provider and is one
#               of the aliases in provider.py: local (default), ollama,
#               cloud or openrouter
#   build       build the images without running
#   logs        follow the logs of all containers
#   down        stop the stack (the model and workspace volumes are kept)
#   export      export the sandbox workspace on the host and push to remote
# No argument means `run local`.

# Exit on error, treat unset variables as errors, and fail on pipe errors
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"  # so the compose file, .env and config/ resolve

die() { echo "runner.sh: $*" >&2; exit 1; }
usage() { die "usage: $0 [run [local|ollama|cloud|openrouter]|build|logs|down|export]"; }

command -v docker >/dev/null || die "docker is not installed or not on the PATH"
docker info >/dev/null 2>&1 || die "cannot reach the Docker daemon (is it running, and are you in the docker group?)"
docker compose version >/dev/null 2>&1 || die "the Docker Compose v2 plugin is missing"

compose=(docker compose --profile app)

# default command => run local with UI
if [[ "${1:-}" == -* ]]; then
  set -- "run" "local" "$@"
fi

command="${1:-run}"

# Only `run` takes a second argument (unless extra flags are passed)
if [ "$#" -gt 3 ] || { [ "$#" -gt 2 ] && [ "$command" != "run" ]; }; then
  usage
fi

case "$command" in
  run)
    mode="$(printf '%s' "${2:-local}" | tr '[:upper:]' '[:lower:]')"
    case "$mode" in
      local|ollama|cloud|openrouter)
        # Shift past command and mode so any remaining flags (like --no-ui) get passed to app
        shift 2 || true
        ;;
      -*|'')
        # If second arg is a flag or omitted, default mode to local and shift past command only
        mode="local"
        shift 1 || true
        ;;
      *) die "unknown MODE '${2:-}' (expected local, ollama, cloud or openrouter)" ;;
    esac
    export MODE="$mode"
    echo "runner.sh: MODE=$MODE" >&2

    "${compose[@]}" build sandbox app
    # `run` attaches the terminal to the harness. Compose starts
    # ollama, the puller and the sandbox first, in depends_on order.
    if [ -t 0 ]; then
      exec "${compose[@]}" run --rm app harness "$@"
    else
      exec "${compose[@]}" run --rm -T app harness "$@"  # no terminal, for example in a pipe or CI
    fi
    ;;
  build)  "${compose[@]}" build sandbox app ;; # build the images without running
  logs)   exec "${compose[@]}" logs -f ;;      # follow the logs of all containers
  down)   exec "${compose[@]}" down ;;         # volumes (models and workspace) are kept
  export)
    if command -v uv >/dev/null 2>&1; then
      exec uv run python3 "$(pwd)/export_workspace.py"
    fi
    exec python3 "$(pwd)/export_workspace.py"
    ;;
  *)      usage ;;
esac
