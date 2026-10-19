#!/usr/bin/env bash
set -e

# checks for bad linting (specific violations)
ruff check --fix

# rewrites files for consistent visual formatting
ruff format

pytest tests/ -v