"""Shared registry used by all tool implementation modules."""

from ..registry import ToolRegistry

# NOT REQUIRED: This registry is used to register tool implementations and their schemas.
# It is shared across all tool implementation modules.
# This behavior is not strictly necessary
registry = ToolRegistry()
