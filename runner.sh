#!/usr/bin/env bash
# Builds the images and opens an interactive harness session.
# Usage: ./init.sh [run [MODE]|build|logs|down]
#   run [MODE]  build and open a session. MODE selects the provider and is one
#               of the aliases in provider.py: local (default), ollama,
#               cloud or openrouter
#   build       build the images without running
#   logs        follow the logs of all containers
#   down        stop the stack (the model and workspace volumes are kept)
# No argument means `run local`.

# Exit on error, treat unset variables as errors, and fail on pipe errors
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"  # so the compose file, .env and config/ resolve

die() { echo "init.sh: $*" >&2; exit 1; }
usage() { die "usage: $0 [run [local|ollama|cloud|openrouter]|build|logs|down]"; }

command -v docker >/dev/null || die "docker is not installed or not on the PATH"
docker info >/dev/null 2>&1 || die "cannot reach the Docker daemon (is it running, and are you in the docker group?)"
docker compose version >/dev/null 2>&1 || die "the Docker Compose v2 plugin is missing"

# Use the host user's Git identity for sandbox commits, without changing Git config.
# Explicit author/committer environment variables take precedence.
host_git_name=""
host_git_email=""
if command -v git >/dev/null; then
  host_git_name="$(git config user.name 2>/dev/null || true)"
  host_git_email="$(git config user.email 2>/dev/null || true)"
fi

if [ -n "$host_git_name" ]; then
  export GIT_AUTHOR_NAME="${GIT_AUTHOR_NAME:-$host_git_name}"
  export GIT_COMMITTER_NAME="${GIT_COMMITTER_NAME:-$host_git_name}"
fi

if [ -n "$host_git_email" ]; then
  export GIT_AUTHOR_EMAIL="${GIT_AUTHOR_EMAIL:-$host_git_email}"
  export GIT_COMMITTER_EMAIL="${GIT_COMMITTER_EMAIL:-$host_git_email}"
fi

compose=(docker compose --profile app)
command="${1:-run}"

# Only `run` takes a second argument
if [ "$#" -gt 2 ] || { [ "$#" -eq 2 ] && [ "$command" != "run" ]; }; then
  usage
fi

case "$command" in
  run)
    mode="$(printf '%s' "${2:-local}" | tr '[:upper:]' '[:lower:]')"
    case "$mode" in
      local|ollama|cloud|openrouter) ;;
      *) die "unknown MODE '${2:-}' (expected local, ollama, cloud or openrouter)" ;;
    esac
    export MODE="$mode"
    echo "init.sh: MODE=$MODE" >&2

    "${compose[@]}" build sandbox app
    # `run` attaches the terminal to the harness. Compose starts
    # ollama, the puller and the sandbox first, in depends_on order.
    if [ -t 0 ]; then
      exec "${compose[@]}" run --rm app
    else
      exec "${compose[@]}" run --rm -T app  # no terminal, for example in a pipe or CI
    fi
    ;;
  build) "${compose[@]}" build sandbox app ;; # build the images without running
  logs)  exec "${compose[@]}" logs -f ;;      # follow the logs of all containers
  down)  exec "${compose[@]}" down ;;         # volumes (models and workspace) are kept
  *)     usage ;;
esac
