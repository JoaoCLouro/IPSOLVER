"""Shared registry used by all tool implementation modules."""

from ..registry import ToolRegistry

# REQUIRED: This registry is used to register tool implementations and their schemas.
# It is shared across all tool implementation modules as a singleton instance, ensuring that all tools are registered in a single, centralized location.
registry = ToolRegistry()
