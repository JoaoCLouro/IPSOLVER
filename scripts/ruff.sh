#!/usr/bin/env bash
set -e

# checks for bad linting (specific violations)
uv run ruff check --fix

# rewrites files for consistent visual formatting
uv run ruff format
