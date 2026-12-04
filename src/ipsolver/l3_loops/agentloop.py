import json
import logging
from enum import Enum
from typing import Any

from ipsolver.defaults import ToolType, tool_type_from_input
from ipsolver.l1_connection_shell.provider import (
    Message,
    MessageRole,
    Provider,
    SandBox,
)
from ipsolver.l2_tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_FINAL_ANSWER_TOOL_NAME = "final_answer"
_FINAL_ANSWER_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": _FINAL_ANSWER_TOOL_NAME,
        "description": (
            "Call this tool ONLY when all requested steps and verifications are "
            "complete and you are ready to deliver the final answer to the user."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": "Complete final response for the user.",
                }
            },
            "required": ["answer"],
        },
    },
}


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
            "Invoke tools only through the structured tool-calling interface; "
            "never output raw XML or pseudo-tool tags such as <tool_call> in your text response. "
            "When tools are available, never reply with plain text mid-task. "
            "Every turn must call a tool: invoke the next action/inspection tool to make progress, "
            "or call final_answer once you have verified all results and are certain of your answer. "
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
            "Once all requested steps are complete, call final_answer with the complete results. "
            "Do not repeat an identical successful call unless the user asks "
            "or there is a specific need to check changed state. "
            "Historical assistant statements may be wrong; current tool outputs take "
            "precedence over saved conversation text. "
            "Respond clearly. If the evidence is insufficient, say you don't know."
        ),
        max_iterations: int = 16,
        require_final_tool: bool = True,
    ):
        self.client = client
        self.sandbox = sandbox
        self.registry = registry
        self.default_prompt = default_prompt
        # NOTE: Default prompt is integrated into the REPL history as a system message at the start of each session.
        self.max_iterations = max_iterations
        self.require_final_tool = require_final_tool
        # The REPL keeps the full transcript in `history`. To avoid re-summarizing it
        # every turn, remember which history was fitted and what it became.
        self._history_src: list[Message] = []
        self._history_fit: list[Message] = []

    def run(self, user_input: str, history: list[Message]) -> Message:
        """
        Runs the agent loop, processing user input and generating responses.

        `history` is never modified: when it no longer fits the context window, a
        shrunk/summarized copy is used for the model and cached on this loop.

        Args:
            user_input (str): The input provided by the user.
            history (list[Message]): The conversation history.

        Returns:
            Message: The final response generated by the agent loop.
        """
        history_src = list(history)
        messages = self._working_history(history)
        # Everything from here on is the current turn: never summarized away.
        turn_start = len(messages)

        ordered_types: list[ToolType] = []
        for tool_type in tool_type_from_input(user_input):
            if tool_type not in ordered_types:
                ordered_types.append(tool_type)

        # Keep tool types already used in the conversation active so short follow-up
        # prompts ("can you run that") do not lose their tool schemas mid-task.
        tool_type_by_name: dict[str, ToolType] = {}
        for tool_type in ToolType:
            for schema in self.registry.get_schemas_for_tool_type(tool_type):
                fn = schema.get("function")
                if isinstance(fn, dict) and fn.get("name"):
                    tool_type_by_name[str(fn["name"])] = tool_type

        for msg in messages:
            if msg.tool_name and msg.tool_name in tool_type_by_name:
                tt = tool_type_by_name[msg.tool_name]
                if tt not in ordered_types:
                    ordered_types.append(tt)
            for call in msg.tool_calls:
                if call.name in tool_type_by_name:
                    tt = tool_type_by_name[call.name]
                    if tt not in ordered_types:
                        ordered_types.append(tt)

        schemas: list[dict[str, Any]] = []
        tool_guidance: list[str] = []

        for tool_type in ordered_types:
            schemas.extend(self.registry.get_schemas_for_tool_type(tool_type))
            tool_guidance.append(tool_type.value)

        if schemas and self.require_final_tool:
            schemas.append(_FINAL_ANSWER_SCHEMA)

        if not messages or messages[0].role is not MessageRole.SYSTEM:
            messages.insert(
                0, Message(role=MessageRole.SYSTEM, content=self.default_prompt)
            )
            turn_start += 1

        if tool_guidance:
            messages.append(
                Message(role=MessageRole.SYSTEM, content="\n\n".join(tool_guidance))
            )
        messages.append(Message(role=MessageRole.USER, content=user_input))

        nudges = 0
        executed_tools = False
        last_batch_key: tuple[tuple[str, str], ...] | None = None
        seen_batches: dict[tuple[tuple[str, str], ...], int] = {}
        stuck_loop = False
        for iteration in range(1, self.max_iterations + 1):
            logger.debug("iteration %d/%d", iteration, self.max_iterations)
            messages, turn_start = self._fit_context(
                messages, schemas, turn_start, history_src
            )
            response = self.client.query(messages, schemas).unwrap_or_else(
                lambda err: Message(
                    role=MessageRole.SYSTEM,
                    content=f"Error ({err.error_code}): {err.reason}",
                    finish_reason="error",
                )
            )
            messages.append(response)

            try:
                need_final_tool = (
                    self.require_final_tool
                    and bool(schemas)
                    and nudges < 1
                    and (not executed_tools or not response.content.strip())
                )
                decision = AgentLoop._process_agent_turn(
                    response,
                    require_final_tool=need_final_tool,
                )
            except ContextLimitExceededError as e:
                return Message(
                    role=MessageRole.SYSTEM,
                    content=f"Error: {e.message}",
                    finish_reason="length",
                )

            if decision == AgentDecision.EXECUTE_TOOL:
                nudges = 0
                real_calls = tuple(
                    tc
                    for tc in response.tool_calls
                    if tc.name != _FINAL_ANSWER_TOOL_NAME
                )
                # If the model batched real tools alongside final_answer, run the real
                # tools first and strip final_answer from the recorded assistant turn
                # so every remaining tool_call_id receives a matching tool response.
                if real_calls:
                    batch_key = tuple(
                        (tc.name, json.dumps(tc.arguments, sort_keys=True, default=str))
                        for tc in real_calls
                    )
                    seen_batches[batch_key] = seen_batches.get(batch_key, 0) + 1
                    if batch_key == last_batch_key or seen_batches[batch_key] >= 3:
                        logger.debug(
                            "duplicate tool batch detected; stopping tool loop"
                        )
                        # Remove the unexecuted assistant tool-call message before fallback summary
                        messages.pop()
                        stuck_loop = True
                        break
                    last_batch_key = batch_key
                    executed_tools = True
                    response.tool_calls = real_calls
                    messages = self._execute_tools(
                        response, self.registry, self.sandbox, messages
                    )
                elif (final_msg := self._extract_final_answer(response)) is not None:
                    return final_msg
            elif decision == AgentDecision.CONTINUE_LOOP:
                nudges += 1
                messages.append(
                    Message(
                        role=MessageRole.USER,
                        content=(
                            "Do not stop with plain text yet. Call the next tool to "
                            "continue working, or call final_answer if you are completely done."
                        ),
                    )
                )
            else:  # EXIT_LOOP or ERROR: the reply is the final message
                return response

        # Circuit-breaker fallback: keep only final_answer bound so the model summarizes
        # cleanly without calling more action tools or leaking raw XML tool tags.
        logger.debug("iteration limit reached, requesting a final answer")
        fallback_schemas = (
            [_FINAL_ANSWER_SCHEMA]
            if (schemas and self.require_final_tool and not stuck_loop)
            else []
        )
        fallback_prompt = (
            "Tool iteration limit reached. Do not call any action tools; "
            "call final_answer now with a summary of what you accomplished and what remains."
            if fallback_schemas
            else "Do not call any more tools; "
            "summarize what you accomplished and answer the user based on the tool results."
        )
        messages.append(Message(role=MessageRole.USER, content=fallback_prompt))
        messages, turn_start = self._fit_context(
            messages, fallback_schemas, turn_start, history_src
        )
        final_response = self.client.query(messages, fallback_schemas).unwrap_or_else(
            lambda err: Message(
                role=MessageRole.SYSTEM,
                content=f"Error after {self.max_iterations} rounds ({err.error_code}): {err.reason}",
                finish_reason="error",
            )
        )
        return self._extract_final_answer(final_response) or final_response

    def _working_history(self, history: list[Message]) -> list[Message]:
        """
        Returns a copy of `history` to build this turn on. If the history seen last
        time is an unchanged prefix of this one, its already-fitted version is reused
        (so a summary is not regenerated) and only the new messages are appended.
        """
        src = self._history_src
        if (
            src
            and len(history) >= len(src)
            and all(a is b for a, b in zip(src, history))
        ):
            return self._history_fit + history[len(src) :]
        return history.copy()

    def _fit_context(
        self,
        messages: list[Message],
        schemas: list[dict[str, Any]],
        turn_start: int,
        history_src: list[Message],
    ) -> tuple[list[Message], int]:
        """
        Makes `messages` fit the context window (shrinking old tool results, then
        summarizing older history) while keeping the current turn verbatim.

        Returns the fitted messages and the new index where the current turn starts.
        """
        fitted = self.client.fit_context(messages, schemas, pin_from=turn_start)
        # The current turn is never summarized, so its length is unchanged.
        new_turn_start = len(fitted) - (len(messages) - turn_start)
        self._history_src = history_src
        self._history_fit = fitted[:new_turn_start]
        return fitted, new_turn_start

    @staticmethod
    def _extract_final_answer(response: Message) -> Message | None:
        final_calls = [
            tc for tc in response.tool_calls if tc.name == _FINAL_ANSWER_TOOL_NAME
        ]
        if not final_calls:
            return None
        answer = str(final_calls[-1].arguments.get("answer") or response.content)
        return Message(
            role=MessageRole.HARNESS,
            content=answer,
            finish_reason="stop",
        )

    @staticmethod
    def _process_agent_turn(
        response: Message, *, require_final_tool: bool = False
    ) -> AgentDecision:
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
                if require_final_tool:
                    logger.debug(
                        "no tool called while final_answer is active; continuing"
                    )
                    return AgentDecision.CONTINUE_LOOP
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
                    role=MessageRole.SANDBOX,
                    content=content,
                    tool_name=tool_call.name,
                    tool_call_id=tool_call.id,
                )
            )
        return messages
