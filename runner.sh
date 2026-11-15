#!/usr/bin/env bash
# Builds the images and opens an interactive harness session.
# Usage: ./init.sh [run|build|logs|down]    (no argument means run)

# Exit on error, treat unset variables as errors, and fail on pipe errors
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"  # so the compose file, .env and config/ resolve

die() { echo "init.sh: $*" >&2; exit 1; }

command -v docker >/dev/null || die "docker is not installed or not on the PATH"
docker info >/dev/null 2>&1 || die "cannot reach the Docker daemon (is it running, and are you in the docker group?)"
docker compose version >/dev/null 2>&1 || die "the Docker Compose v2 plugin is missing"

compose=(docker compose --profile app)

case "${1:-run}" in
  run)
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
  *)     die "usage: $0 [run|build|logs|down]" ;;
esac
