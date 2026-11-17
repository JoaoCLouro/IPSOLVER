import json
import logging
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

from ipsolver.l1_connection_shell.provider import (
    Message,
    MessageRole,
    Provider,
    SandBox,
)
from ipsolver.l2_tools.registry import ToolRegistry

_FILESYSTEM_TOOLS = frozenset(
    {
        "read_file",
        "write_file",
        "delete_file",
        "create_file",
        "create_directory",
        "delete_directory",
        "list_files_under_dir",
        "list_directories_under_dir",
        "file_system_under_dir",
    }
)
_SHELL_TOOLS = frozenset({"run_command"})

# Substring matches on the lowercased user input. A false positive only adds
# tools, so these can be loose.
_KEYWORDS: dict[str, tuple[str, ...]] = {
    "git": (
        "git",
        "commit",
        "branch",
        "merge",
        "stash",
        "push",
        "pull",
        "fetch",
        "diff",
        "blame",
        "revert",
        "rebase",
        "checkout",
        "repo",
        "remote",
        "conflict",
        "staged",
        "unstage",
    ),
    "filesystem": (
        "file",
        "folder",
        "dir",
        "path",
        "workspace",
        "read",
        "write",
        "create",
        "delete",
        "remove",
        "list",
        "content",
        "save",
        "open",
    ),
    "shell": (
        "run",
        "execute",
        "command",
        "shell",
        "terminal",
        "bash",
        "script",
        "install",
        "build",
        "test",
        "python",
        "npm",
        "make",
    ),
}


def _tool_group(name: str) -> str | None:
    if name.startswith("git_"):
        return "git"
    if name in _FILESYSTEM_TOOLS:
        return "filesystem"
    if name in _SHELL_TOOLS:
        return "shell"
    return None  # unknown (e.g. newly added) tools are never filtered out


def select_schemas(
    schemas: list[dict[str, Any]], user_input: str
) -> list[dict[str, Any]]:
    """
    Returns only the tool schemas relevant to the user's request, in their
    original order. Order and content stay identical for the same input, so
    the model's prompt prefix stays cacheable across loop iterations.

    If no keyword matches, every tool is returned rather than guessing.
    """
    text = user_input.lower()
    wanted = {
        group
        for group, words in _KEYWORDS.items()
        if any(word in text for word in words)
    }
    if not wanted:
        return schemas
    return [
        s
        for s in schemas
        if (group := _tool_group(s["function"]["name"])) is None or group in wanted
    ]


class ContextLimitExceededError(Exception):
    """Raised when an agent response exceeds the allowed context limit."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class AgentDecision(str, Enum):
    EXECUTE_TOOL = "EXECUTE_TOOL"
    EXIT_LOOP = "EXIT_LOOP"
    CONTINUE_LOOP = "CONTINUE_LOOP"
    ERROR = "ERROR"


class AgentLoop:
    def __init__(
        self,
        client: Provider,
        sandbox: SandBox,
        registry: ToolRegistry,
        default_prompt: str = (
            "You are a helpful assistant with access to tools. "
            "Use tools to inspect the filesystem, repository, or other external state. "
            "Follow each tool's declared parameter schema exactly. "
            "For tools with no parameters, send an empty argument object {}. "
            "Do not invent parameters such as args or initial_branch. "
            "If a tool reports invalid arguments, correct the arguments using its schema; "
            "do not infer that the workspace or repository needs initialization. "
            "Base your answer on the actual returned tool results. "
            "Do not claim actions occurred unless their tool results confirm success. "
            "Track every action and verification requested by the user. "
            "A successful tool call completes only that step, not the entire request. "
            "Continue until all requested steps are completed or a failure blocks progress. "
            "Run dependent steps only after receiving successful results for their prerequisites. "
            "For example, when asked to commit, show the author, and verify status: "
            "first commit; after success inspect the latest commit and Git status; "
            "then report the observed results. Commit success alone does not verify "
            "authorship or the final working-tree state. "
            "Never describe repository state, authorship, or verification as observed "
            "unless a tool result supports it. Explicitly identify unfinished or blocked steps. "
            "Once all requested steps are complete, report the results and stop. "
            "Do not repeat an identical successful call unless the user asks "
            "or there is a specific need to check changed state. "
            "Historical assistant statements may be wrong; current tool outputs take "
            "precedence over saved conversation text. "
            "Respond clearly. If the evidence is insufficient, say you don't know."
        ),
        max_iterations: int = 8,
    ):
        self.client = client
        self.sandbox = sandbox
        self.registry = registry
        self.default_prompt = default_prompt
        # NOTE: Default prompt is integrated into the REPL history as a system message at the start of each session.
        self.max_iterations = max_iterations

    def run(self, user_input: str, history: list[Message]) -> Message:
        """
        Runs the agent loop, processing user input and generating responses.

        Args:
            user_input (str): The input provided by the user.
            history (list[Message]): The conversation history.

        Returns:
            Message: The final response generated by the agent loop.
        """
        messages = history.copy()
        messages.append(Message(role=MessageRole.USER, content=user_input))
        schemas = select_schemas(self.registry.get_schemas(), user_input)

        for iteration in range(1, self.max_iterations + 1):
            logger.debug("iteration %d/%d", iteration, self.max_iterations)
            response = self.client.query(messages, schemas).unwrap_or_else(
                lambda _: Message(
                    role=MessageRole.SYSTEM,
                    content="Error: Unable to generate a response.",
                    finish_reason="error",
                )
            )
            messages.append(response)

            try:
                decision = AgentLoop._process_agent_turn(response)
            except ContextLimitExceededError as e:
                return Message(
                    role=MessageRole.SYSTEM,
                    content=f"Error: {e.message}",
                    finish_reason="length",
                )

            if decision == AgentDecision.EXECUTE_TOOL:
                messages = self._execute_tools(
                    response, self.registry, self.sandbox, messages
                )
            else:  # EXIT_LOOP or ERROR: the reply is the final message
                return response

        # Out of iterations: ask once more without tools so the user gets a summary
        logger.debug("iteration limit reached, requesting a final answer")
        return self.client.query(messages, []).unwrap_or_else(
            lambda _: Message(
                role=MessageRole.SYSTEM,
                content=f"Error: no final answer after {self.max_iterations} rounds.",
                finish_reason="error",
            )
        )

    @staticmethod
    def _process_agent_turn(response: Message) -> AgentDecision:
        """
        Processes the agent's response and determines the next action.

        Raises:
            ContextLimitExceededError: IF the response was too large for the token limit
        """

        finish_reason = getattr(response, "finish_reason", None)
        logger.debug("parsing %s", finish_reason)

        if getattr(response, "tool_calls", None):
            logger.debug("tool call trigger sent")
            return AgentDecision.EXECUTE_TOOL

        # Check for finish_reason in the response to determine if the loop should exit
        match finish_reason:
            case "stop" | "load":
                logger.debug("loop exit trigger sent")
                return AgentDecision.EXIT_LOOP
            case "length":
                raise ContextLimitExceededError(
                    "The response exceeded the maximum token limit."
                )
            case "error":
                return AgentDecision.ERROR
            case _:
                # Not used in the current implementation, but could be useful for future extensions
                logger.debug("invalid finish_reason sent")
                return AgentDecision.EXIT_LOOP

    @staticmethod
    def _execute_tools(
        response: Message,
        registry: ToolRegistry,
        sandbox: SandBox,
        messages: list[Message],
    ) -> list[Message]:
        for tool_call in response.tool_calls:
            if registry.get(tool_call.name) is None:
                content = f"Error: Tool '{tool_call.name}' not found in the registry."
            else:
                tool_req = Message(
                    role=MessageRole.HARNESS,
                    tool_name=tool_call.name,
                    content=json.dumps(tool_call.arguments),
                )
                content = (
                    sandbox.query(tool_req)
                    .unwrap_or_else(
                        lambda err, name=tool_call.name: Message(  # type: ignore[misc]
                            role=MessageRole.SYSTEM,
                            content=f"Error: tool '{name}' failed ({err.error_code}): {err.reason}",
                        )
                    )
                    .content
                )
            messages.append(
                Message(
                    role=MessageRole.SANDBOX, content=content, tool_name=tool_call.name
                )
            )
        return messages
