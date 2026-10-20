#!/usr/bin/env bash
set -e

# Enough for now
uv run pytest tests/ -v
