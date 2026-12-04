from __future__ import (
    annotations,  # Prevents NameError on TYPE_CHECKING annotations at runtime
)

import enum
import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http import client as HTTPClient
from typing import TYPE_CHECKING, Any, ClassVar, cast

import httpx
from ollama import ChatResponse, Client, ResponseError

from ipsolver.defaults import (
    OLLAMA_LOCAL_URL,
    OPENROUTER_URL,
    SANDBOX_LOCAL_URL,
)

if TYPE_CHECKING:
    from llmlingua import PromptCompressor

logger = logging.getLogger(__name__)


"""
    A module for managing connections to different types of services.
    Provides classes and methods to establish connections, send requests, and handle responses
    for both local and cloud-based services as well as a sandbox environment.
    The module includes error handling and result unwrapping for query responses.
"""


DEFAULT_CONTEXT_LENGTH = 8192
_MAX_FALLBACK_MODELS = 2  # maximum number of fallback models to try for OpenRouter

_XML_TOOL_BLOCK_RE = re.compile(
    r"<(?:[\w-]+:)?tool_call>\s*(.*?)\s*</(?:[\w-]+:)?tool_call>",
    re.DOTALL,
)
_XML_INVOKE_RE = re.compile(
    r'<invoke\s+name="([^"]+)">(.*?)</invoke>',
    re.DOTALL,
)
_XML_INVOKE_PARAM_RE = re.compile(
    r'<parameter\s+name="([^"]+)">(.*?)</parameter>',
    re.DOTALL,
)
_XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>")
_XML_FUNC_PARAM_RE = re.compile(
    r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)


def _coerce_xml_arg(raw: str, prop_schema: Any) -> object:
    """Coerces stringified XML parameter values to match the JSON schema's scalar type."""
    if isinstance(prop_schema, dict):
        expected = prop_schema.get("type")
        if expected == "boolean":
            low = raw.lower()
            if low == "true":
                return True
            if low == "false":
                return False
        elif expected == "integer":
            try:
                return int(raw)
            except ValueError:
                pass
        elif expected == "number":
            try:
                return float(raw)
            except ValueError:
                pass
    return raw


def _extract_xml_tool_calls(
    content: str, tool_schemas: Sequence[dict[str, object]]
) -> tuple[str, tuple[ToolCall, ...]]:
    """Recovers tool calls when an upstream provider leaks XML tool tags into `content`."""
    props_by_name: dict[str, dict[str, Any]] = {}
    for schema in tool_schemas:
        fn = schema.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            params = fn.get("parameters")
            props = params.get("properties") if isinstance(params, dict) else None
            props_by_name[str(fn["name"])] = props if isinstance(props, dict) else {}

    if not props_by_name:
        return content, ()

    extracted: list[ToolCall] = []

    def _replace(match: re.Match[str]) -> str:
        body = match.group(1)

        if body.startswith("{"):
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                name = str(parsed.get("name") or "")
                raw_args = parsed.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except ValueError:
                        raw_args = None
                if name in props_by_name and isinstance(raw_args, dict):
                    extracted.append(
                        ToolCall(name, dict(raw_args), id=f"xml_call_{len(extracted)}")
                    )
                    return ""

        invokes = list(_XML_INVOKE_RE.finditer(body))
        if invokes and all(m.group(1) in props_by_name for m in invokes):
            for inv in invokes:
                name = inv.group(1)
                props = props_by_name[name]
                args: dict[str, object] = {
                    p.group(1): _coerce_xml_arg(
                        p.group(2).strip(), props.get(p.group(1))
                    )
                    for p in _XML_INVOKE_PARAM_RE.finditer(inv.group(2))
                }
                extracted.append(ToolCall(name, args, id=f"xml_call_{len(extracted)}"))
            return ""

        func = _XML_FUNC_RE.search(body)
        if func and func.group(1) in props_by_name:
            name = func.group(1)
            props = props_by_name[name]
            args = {
                p.group(1): _coerce_xml_arg(p.group(2).strip(), props.get(p.group(1)))
                for p in _XML_FUNC_PARAM_RE.finditer(body)
            }
            extracted.append(ToolCall(name, args, id=f"xml_call_{len(extracted)}"))
            return ""

        return match.group(0)

    cleaned = _XML_TOOL_BLOCK_RE.sub(_replace, content).strip()
    return cleaned, tuple(extracted)


def _env_int(name: str, default: int) -> int:
    """Reads a positive integer from the environment, falling back to `default`."""
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def _env_bool(name: str, default: bool = False) -> bool:
    """Reads a boolean flag from the environment."""
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


# How long Ollama keeps the model loaded after a request: -1 means until it is
# explicitly unloaded (a bare number is seconds, so 1 would unload after one second).
KEEP_ALIVE = -1


LOCAL_ALIASES = ["ollama", "local"]
CLOUD_ALIASES = ["openrouter", "cloud"]
OPENROUTER_STATUS_HINTS: dict[int, str] = {
    402: "Insufficient credits",
    403: "Request blocked (moderation)",
    404: "Model or endpoint not found, or no provider supports tool use",
    502: "Model/provider is down or returned an invalid response",
    503: "No available provider for this model",
}


class ProviderType(enum.Enum):
    OLLAMA = "OLLAMA"
    OPENROUTER = "OPENROUTER"


class MessageRole(enum.Enum):
    HARNESS = 7869
    SANDBOX = 7868
    SYSTEM = "system"
    USER = "user"


# Role setters for ollama messages
WIRE_ROLE: dict[MessageRole, str] = {
    MessageRole.HARNESS: "assistant",
    MessageRole.SANDBOX: "tool",
    MessageRole.SYSTEM: "system",
    MessageRole.USER: "user",
}


@dataclass(frozen=True, slots=True)
class ToolCall:
    """
    A class representing a tool call in the query.

    Attributes:
        name (str): The name of the tool.
        arguments (dict[str, object]): The arguments for the tool call.
        id (str): Tool call ID used by OpenAI/OpenRouter tool responses.
    """

    name: str
    arguments: dict[str, object]
    id: str = ""  # needed for openrouter, optional ollama placeholder


class Message:
    """
    A class representing a message to be sent in a query.

    Attributes:
        content (str): The content of the message.
        role (MessageRole): The role of the message sender.
        tool_calls (tuple[ToolCall, ...]): A tuple of tool calls associated with the message.
        tool_name (str | None): The name of the tool associated with the message, if any.
        tool_call_id (str): The tool call ID on SANDBOX tool result messages, if any.
        compressed (bool): True once the content was shrunk by the ContextCompressor, so it is never shrunk twice.
        summary (bool): True if this message stands in for older messages that were summarized away.


    Message Structure:
        Harness -> OLLAMA:
            {
                "role": "assistant",
                "content": request/prompt text,
                "tool_calls": [ # optional, only present if the model requests a tool call
                    {
                        "function": {
                            "name": "tool_name",
                            "arguments": {"arg1": "value1", "arg2": "value2"}
                        }
                    }
                ]
            }
        OLLAMA -> Harness:
            {
                "role": "assistant",
                "content": response text,
                "tool_calls": [ # empty if no tool calls were requested
                    {
                        "function": {
                            "name": "tool_name",
                            "arguments": {"arg1": "value1", "arg2": "value2"}
                        }
                    }
                ]
            }
        Harness -> SANDBOX:
            {
                "name": "tool_name",
                "arguments": "Tool arguments",
            }

        SANDBOX -> Harness:
            {
                "role": "tool",
                "content": "Tool execution result",
                "tool_name": "tool_name"
            }
    """

    def __init__(
        self,
        role: MessageRole,
        content: str,
        tool_calls: tuple[ToolCall, ...] = (),
        tool_name: str | None = None,
        tool_call_id: str = "",
        finish_reason: str = "",
        compressed: bool = False,
        summary: bool = False,
    ):
        self.role: MessageRole = role
        self.content: str = content
        self.tool_calls: tuple[ToolCall, ...] = (
            tool_calls  # on the model's tool requests
        )
        self.tool_name: str | None = (
            tool_name  # on SANDBOX messages carrying a tool result
        )
        self.tool_call_id: str = (
            tool_call_id  # on SANDBOX messages carrying a tool result
        )
        self.finish_reason: str = (
            finish_reason  # on the model's final response; "" means not finished yet
        )
        self.compressed: bool = compressed  # content was shrunk to fit the context window; never shrink twice
        self.summary: bool = (
            summary  # stands in for older messages summarized to fit the context window
        )

    def with_content(self, content: str, *, compressed: bool = False) -> Message:
        """Returns a copy of this message with new content; the original is left untouched."""
        return Message(
            role=self.role,
            content=content,
            tool_calls=self.tool_calls,
            tool_name=self.tool_name,
            tool_call_id=self.tool_call_id,
            finish_reason=self.finish_reason,
            compressed=compressed,
            summary=self.summary,
        )

    def __str__(self):
        return self.content


class QueryError(Exception):
    """
    Custom exception class for handling query errors.

    API:
        - __init__(error_code: int, reason: str): Initializes the error with a specific error code and reason.
        - is_client_error() -> bool: Checks if the error is a client-side error (HTTP status code 4xx).
        - is_server_error() -> bool: Checks if the error is a server-side error (HTTP status code 5xx).
    """

    def __init__(self, error_code: int, reason: str):
        self.error_code = error_code
        self.reason = reason
        # super() enables raising the exception with the custom message
        super().__init__(f"QueryError {error_code}: {reason}")

    def is_client_error(self) -> bool:
        """
        Checks if the error is a client-side error (HTTP status code 4xx).

        Returns:
            bool: True if the error is a client-side error, False otherwise.
        """
        return 400 <= self.error_code < 500

    def is_server_error(self) -> bool:
        """
        Checks if the error is a server-side error (HTTP status code 5xx).

        Returns:
            bool: True if the error is a server-side error, False otherwise.
        """
        return 500 <= self.error_code < 600


class QueryResult:
    """
    A class representing the result of a query.

    Attributes:
        result (str): The result of the query.
        error (int): The error that occurred during the query
        reason (str): The reason for the error, if any.
        role (MessageRole): The role of the message sender.
        tool_calls (tuple[ToolCall, ...]): A tuple of tool calls associated with the message.
        thinking (str | None): The thinking process of the message, if any.
        prompt_tokens (int): The number of tokens in the prompt.
        completion_tokens (int): The number of tokens in the completion.
        finish_reason (str): The reason for finishing the query.

    API:
        - unwrap_or_else(fn: Callable[[QueryError], Message]) -> Message: Unwraps the result or applies a function to the error.
        - map_err(func: Callable[[QueryError], QueryError]) -> QueryResult: Applies a function to the error and returns a new QueryResult.
    """

    def __init__(
        self,
        result: str,
        error: int,
        reason: str,
        role: MessageRole = MessageRole.SYSTEM,
        tool_calls: tuple[ToolCall, ...] = (),
        thinking: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        finish_reason: str = "",
    ):
        self.err = QueryError(error, reason) if error != HTTPStatus.OK.value else None
        self.result = (
            Message(role, result, tool_calls=tool_calls, finish_reason=finish_reason)
            if self.err is None
            else None
        )
        self.thinking = thinking
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.finish_reason = finish_reason

    def unwrap_or_else(self, fn: Callable[[QueryError], Message]) -> Message:
        """
        Unwraps the QueryResult, returning the result if no error occurred, or applies a function to the error and returns the result.

        Args:
            fn (callable): A function that takes a QueryError and returns a Message.
        Returns:
            Message: The result of the query if no error occurred, or the result of applying the function to the error.
        """
        if self.err is not None:
            return fn(self.err)
        assert self.result is not None
        return self.result

    def map_err(self, func: Callable[[QueryError], Any]) -> Any:
        """
        Applies a function to the error of the query if an error occurred.

        Args:
            func (callable): A function to apply to the error.

        Returns:
            Any: The result of applying the function to the error, or the QueryResult itself if no error occurred.
        """
        if self.err is None:
            return self
        return func(self.err)


# (instructions, text) -> summary text. Raises or returns "" on failure.
Summarizer = Callable[[str, str], str]


class ContextCompressor:
    """
    Keeps a conversation inside the model's context window.

    Meant to be called from the agent loop (via Provider.fit_context), NOT from
    Provider.query: the loop must replace its history with the returned list so
    shrunk messages stay shrunk on every later turn.

    Policy, in order, stopping as soon as the conversation fits:
        1. Shrink old SANDBOX (tool result) messages, oldest first, and only by as
           much as the overflow requires (never below a small floor). LLMLingua-2
           does the shrinking, force-keeping digits and line breaks; if it cannot
           be loaded or fails, head+tail truncation is used instead.
        2. Summarize history: everything between the task statement (leading
           SYSTEM messages and the first USER message) and a recent tail is
           replaced by one summary message written by the LLM itself. The tail
           never starts with an orphaned tool result, and the summary is rebuilt
           down to ~60% of the budget so this does not run again next turn.
           If summarization fails, the old messages are replaced by a short
           "omitted" note, which is still better than Ollama silently
           truncating the front of the prompt.
    The heavy model is loaded lazily, only when the cheap estimate says the
    conversation might not fit.
    """

    # Deliberately pessimistic (code/JSON run ~2 chars per token) so the cheap
    # check can only trigger the precise one unnecessarily, never skip it wrongly.
    _FAST_CHARS_PER_TOKEN = 2.0
    # The BERT tokenizer is not the Ollama model's tokenizer: keep a margin.
    _SAFETY_FACTOR = 0.85
    _PER_MESSAGE_OVERHEAD = 8
    _MIN_MESSAGE_TOKENS = 128
    SUMMARY_MAX_TOKENS = 512
    _SUMMARY_TARGET_FRACTION = 0.6
    _SUMMARY_HEADER = "[Summary of the earlier conversation]\n"
    SUMMARY_INSTRUCTIONS = (
        "You compress the earlier part of an agent conversation so the agent can "
        "continue the task without it. Write a terse plain-text summary. Keep: the "
        "goal, decisions made, key facts, numbers, names, file paths, which tool "
        "calls were made and what they returned, errors hit, and what is still "
        "open. If an EXISTING SUMMARY is given, merge the new messages into it "
        "rather than repeating it. No preamble, no commentary."
    )
    _MODEL_NAME = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
    _FORCE_TOKENS: ClassVar[list[str]] = ["\n", ".", "?", "!", ","]
    _TRUNCATION_MARKER = "\n[... truncated ...]\n"

    def __init__(
        self,
        context_length: int,
        output_reserve: int,
        summarizer: Summarizer | None = None,
        enable_llmlingua: bool = False,
    ) -> None:
        self.context_length = context_length
        self.output_reserve = output_reserve
        self._summarizer = summarizer
        self.enable_llmlingua = enable_llmlingua
        self._compressor: PromptCompressor | None = None
        self._load_failed = False
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, summarizer: Summarizer | None = None) -> ContextCompressor:
        """Create a ContextCompressor instance from environment variables."""
        context_length = _env_int("CONTEXT_LENGTH", DEFAULT_CONTEXT_LENGTH)
        max_tokens = _env_int("MAX_TOKENS", context_length // 4)
        enable_llmlingua = _env_bool("ENABLE_LLMLINGUA", False)
        return cls(
            context_length,
            min(max_tokens, context_length // 4),
            summarizer,
            enable_llmlingua=enable_llmlingua,
        )

    @property
    def summary_tokens(self) -> int:
        """Output cap for one summarization call (also the space reserved for the summary)."""
        return min(self.SUMMARY_MAX_TOKENS, self.context_length // 8)

    def fit(
        self,
        messages: list[Message],
        tool_schemas: list[dict[str, object]],
        pin_from: int | None = None,
    ) -> list[Message]:
        """
        Returns `messages`, with old tool results shrunk (and, if that is not
        enough, older history summarized) when the conversation would not fit.
        Never mutates the input. If it still cannot fit, it logs a warning and
        returns the best effort.

        `pin_from`: messages from this index on are never summarized (their tool
        results may still be shrunk), so the current turn survives intact. That
        suffix keeps its length, so it starts at len(result) - (len(messages) - pin_from).
        """
        budget = self._input_budget(tool_schemas)

        # Cheap path: no model, no tokenizer.
        if self._estimate_total(messages) <= budget:
            return messages

        # Precise path (loads the tokenizer once).
        counts = [self._count(m.content) for m in messages]
        overheads = [self._overhead(m) for m in messages]
        overflow = sum(counts) + sum(overheads) - budget
        if overflow <= 0:
            return messages

        fitted = list(messages)
        for i, msg in enumerate(messages):
            if overflow <= 0:
                break
            if msg.role is not MessageRole.SANDBOX or msg.compressed:
                continue
            target = max(self._MIN_MESSAGE_TOKENS, counts[i] - overflow)
            if target >= counts[i]:
                continue
            shrunk = self._shrink(msg.content, target)
            saved = counts[i] - self._count(shrunk)
            if saved <= 0:
                continue
            fitted[i] = msg.with_content(shrunk, compressed=True)
            overflow -= saved

        if overflow > 0:
            # Tool results are as small as they go; summarize old history.
            for i, msg in enumerate(fitted):
                counts[i] = self._count(msg.content)
            fitted = self._summarize_history(
                fitted, counts, overheads, budget, pin_from
            )

            # Last resort: if a single turn is still over budget, trim SANDBOX
            # results below _MIN_MESSAGE_TOKENS so Ollama doesn't truncate the prompt.
            remaining = (
                sum(self._count(m.content) + self._overhead(m) for m in fitted) - budget
            )
            if remaining > 0:
                for i, msg in enumerate(fitted):
                    if remaining <= 0:
                        break
                    if msg.role is MessageRole.SANDBOX:
                        cur = self._count(msg.content)
                        target = max(32, cur - remaining)
                        if target < cur:
                            shrunk = self._truncate(msg.content, target)
                            remaining -= cur - self._count(shrunk)
                            fitted[i] = msg.with_content(shrunk, compressed=True)
        return fitted

    # ---- history summarization

    def _summarize_history(
        self,
        messages: list[Message],
        counts: list[int],
        overheads: list[int],
        budget: int,
        pin_from: int | None = None,
    ) -> list[Message]:
        """
        Summarize the history of messages to fit within the given budget.
        """
        costs = [c + o for c, o in zip(counts, overheads, strict=True)]
        head_end = self._head_end(messages)
        cut = self._tail_start(messages, costs, head_end, budget, pin_from)
        if cut <= head_end:
            logger.warning(
                "Nothing left to summarize; context is ~%d tokens over budget",
                sum(costs) - budget,
            )
            return messages

        middle = messages[head_end:cut]
        text = self._summarize_messages(middle)
        if text is None:
            logger.warning(
                "Summarization failed; omitting %d old messages", len(middle)
            )
            text = f"{len(middle)} earlier messages were omitted to fit the context window."
        summary = Message(
            MessageRole.USER,
            self._SUMMARY_HEADER + text,
            compressed=True,
            summary=True,
        )
        result = messages[:head_end] + [summary] + messages[cut:]

        total = (
            sum(costs[:head_end])
            + self._count(summary.content)
            + self._PER_MESSAGE_OVERHEAD
            + sum(costs[cut:])
        )
        if total > budget:
            logger.warning(
                "Context still ~%d tokens over budget after summarizing", total - budget
            )
        return result

    @staticmethod
    def _head_end(messages: list[Message]) -> int:
        """Index just after the task statement: the first real USER message (and anything before it)."""
        for i, msg in enumerate(messages):
            if msg.role is MessageRole.USER and not msg.summary:
                return i + 1
        lead = 0
        while lead < len(messages) and messages[lead].role is MessageRole.SYSTEM:
            lead += 1
        return lead

    def _tail_start(
        self,
        messages: list[Message],
        costs: list[int],
        head_end: int,
        budget: int,
        pin_from: int | None = None,
    ) -> int:
        """Index where the verbatim tail begins; everything in [head_end, index) gets summarized."""
        room = (
            int(budget * self._SUMMARY_TARGET_FRACTION)
            - sum(costs[:head_end])
            - self.summary_tokens
        )
        cut = len(messages) - 1  # the newest message is always kept
        if pin_from is not None:
            cut = min(cut, max(pin_from, 0))  # so is everything from pin_from on
        used = sum(costs[cut:])
        while cut - 1 >= head_end and used + costs[cut - 1] <= room:
            cut -= 1
            used += costs[cut]
        # A tool result must stay with the assistant message that requested it.
        while cut > head_end and messages[cut].role is MessageRole.SANDBOX:
            cut -= 1
        return cut

    def _summarize_messages(self, middle: list[Message]) -> str | None:
        """Folds `middle` into one summary in size-bounded rounds. None means it failed."""
        limit = max((self.context_length - self.summary_tokens) // 2, 256)
        cap = max(limit // 2, self._MIN_MESSAGE_TOKENS)

        running = ""
        # The lines to be summarized in the current round.
        # When they exceed the limit, they are folded into `running`.
        pending: list[str] = []
        used = 0
        for msg in middle:
            if msg.summary:
                running = msg.content.removeprefix(self._SUMMARY_HEADER)
                continue
            line = self._render(msg, cap)
            cost = self._estimate_text(line)
            if pending and used + cost > limit:
                folded = self._fold(running, pending)
                if folded is None:
                    return None
                running, pending, used = folded, [], 0
            pending.append(line)
            used += cost
        if pending:
            return self._fold(running, pending)
        return running or None

    def _fold(self, running: str, lines: list[str]) -> str | None:
        """Summarizes `lines` and appends it to `running`. Returns None on failure."""
        if self._summarizer is None:
            return None
        prompt = f"EXISTING SUMMARY:\n{running}\n\n" if running else ""
        prompt += "NEW MESSAGES:\n" + "\n\n".join(lines)
        try:
            text = self._summarizer(self.SUMMARY_INSTRUCTIONS, prompt).strip()
        except Exception:
            logger.exception("History summarization call failed")
            return None
        return text or None

    def _render(self, msg: Message, cap_tokens: int) -> str:
        """Renders a message into a string suitable for summarization, truncating if necessary."""
        content = self._truncate(msg.content, cap_tokens)
        if msg.role is MessageRole.USER:
            return f"USER: {content}"
        if msg.role is MessageRole.SYSTEM:
            return f"SYSTEM: {content}"
        if msg.role is MessageRole.SANDBOX:
            return f"TOOL RESULT ({msg.tool_name or 'tool'}): {content}"
        line = f"ASSISTANT: {content}"
        if msg.tool_calls:
            calls = "; ".join(
                f"{c.name}({json.dumps(c.arguments, default=str)})"
                for c in msg.tool_calls
            )
            line += f"\nASSISTANT TOOL CALLS: {self._truncate(calls, cap_tokens)}"
        return line

    # ---- budget and token accounting

    def _input_budget(self, tool_schemas: list[dict[str, object]]) -> int:
        """How many tokens the input can take, given the context length and output reserve."""
        usable = int((self.context_length - self.output_reserve) * self._SAFETY_FACTOR)
        schema_tokens = self._estimate_text(json.dumps(tool_schemas, default=str))
        return max(usable - schema_tokens, self._MIN_MESSAGE_TOKENS)

    def _estimate_text(self, text: str) -> int:
        return math.ceil(len(text) / self._FAST_CHARS_PER_TOKEN)

    def _overhead(self, msg: Message) -> int:
        """Tokens a message costs beyond its content: role framing and tool-call payloads."""
        extra = self._PER_MESSAGE_OVERHEAD
        for call in msg.tool_calls:
            extra += self._estimate_text(
                call.name + json.dumps(call.arguments, default=str)
            )
        return extra

    def _estimate_total(self, messages: list[Message]) -> int:
        return sum(self._estimate_text(m.content) + self._overhead(m) for m in messages)

    def _count(self, text: str) -> int:
        compressor = self._load()
        if compressor is None:
            return self._estimate_text(text)
        try:
            return int(compressor.get_token_length(text))
        except Exception:
            logger.exception("LLMLingua token count failed; using estimate")
            return self._estimate_text(text)

    # ---- shrinking

    def _shrink(self, text: str, target_tokens: int) -> str:
        compressor = self._load()
        if compressor is not None:
            try:
                result: dict[str, Any] = compressor.compress_prompt(
                    [text],
                    target_token=target_tokens,
                    force_tokens=list(self._FORCE_TOKENS),
                    force_reserve_digit=True,
                    drop_consecutive=True,
                )
                shrunk = str(result["compressed_prompt"]).strip()
                if shrunk:
                    return shrunk
            except Exception:
                logger.exception("LLMLingua compression failed; truncating instead")
        return self._truncate(text, target_tokens)

    def _truncate(self, text: str, target_tokens: int) -> str:
        """Keeps the head and the tail (usually the most informative parts) of the text."""
        max_chars = int(target_tokens * self._FAST_CHARS_PER_TOKEN)
        if len(text) <= max_chars:
            return text
        keep = max(max_chars - len(self._TRUNCATION_MARKER), 0)
        head = keep * 2 // 3
        tail = keep - head
        end = text[len(text) - tail :] if tail > 0 else ""
        return text[:head] + self._TRUNCATION_MARKER + end

    def _load(self) -> PromptCompressor | None:
        """Lazily loads LLMLingua-2 when ENABLE_LLMLINGUA is truthy. Returns None otherwise."""
        if (
            not self.enable_llmlingua
            or self._compressor is not None
            or self._load_failed
        ):
            return self._compressor
        with self._lock:
            if self._compressor is None and not self._load_failed:
                try:
                    os.environ.setdefault("TQDM_DISABLE", "1")
                    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

                    import torch
                    import tqdm
                    import transformers

                    tqdm.tqdm.set_lock(threading.RLock())
                    transformers.utils.logging.disable_progress_bar()

                    from llmlingua import PromptCompressor

                    self._compressor = PromptCompressor(
                        model_name=self._MODEL_NAME,
                        use_llmlingua2=True,
                        device_map="cuda" if torch.cuda.is_available() else "cpu",
                    )
                except Exception:
                    logger.exception("Could not load LLMLingua; using truncation")
                    self._load_failed = True
        return self._compressor


class Provider:
    """
    A class to manage connections to different types of services (local or cloud) and send queries.

    Attributes:
        provider (ProviderType): Type of provider in use (OLLAMA, OPENROUTER).
        model (str): The model to use for the connection.
        _client (Client): The client used to communicate with the LLM.

    API:
        query(url: str, message: Message) -> QueryResult: Sends a query to the service and returns the result.
        destroy() -> None: Closes the connection and cleans up resources.
    """

    _RETRYABLE_STATUSES: ClassVar[frozenset[int]] = frozenset({429, 502, 503, 504})

    def __init__(
        self,
        provider: ProviderType = ProviderType.OLLAMA,
        model: str = os.getenv("OLLAMA_MODEL", "qwen3:1.7b"),
        dry_run: bool = False,
        fallback_models: Sequence[str] | None = None,
    ):
        """
        Initializes the Provider with the specified connection type.

        Args:
            provider (ProviderType): Type of provider in use (OLLAMA, OPENROUTER).
            model (str): The model to use for the connection.
            dry_run (bool): If True, does not establish a connection (used for testing).
            fallback_models (Sequence[str] | None): Optional ordered backup models for OpenRouter.
        """

        self.provider = provider
        self.fallback_models: list[str] = []
        self._keep_alive = KEEP_ALIVE
        self._context = ContextCompressor.from_env(self._summarize)
        self._client: Client | httpx.Client | None
        if provider == ProviderType.OLLAMA:
            self.model = model
            self._client = Client(
                host=OLLAMA_LOCAL_URL,
                timeout=httpx.Timeout(300.0, connect=60.0, read=300.0, write=60.0),
            )

            # Load the model into memory using a load query to the Ollama client.
            # This is a blocking call that ensures the model is ready for use.
            if not dry_run:
                try:
                    # stream=False: a streamed call is a lazy generator and would
                    # never actually send the request.
                    self._client.generate(
                        model=model,
                        prompt="",
                        keep_alive=self._keep_alive,
                        stream=False,
                        options={"num_ctx": self._context.context_length},
                    )
                except HTTPClient.HTTPException as e:
                    raise QueryError(
                        HTTPStatus.INTERNAL_SERVER_ERROR.value,
                        str(e),
                    ) from e
                except ResponseError as e:
                    raise QueryError(
                        e.status_code
                        if e.status_code > 0
                        else HTTPStatus.INTERNAL_SERVER_ERROR.value,
                        e.error,
                    ) from e
                except httpx.TimeoutException as e:
                    raise QueryError(
                        HTTPStatus.GATEWAY_TIMEOUT.value,
                        "Ollama load timed out.",
                    ) from e
                except httpx.TransportError as e:
                    raise QueryError(
                        HTTPStatus.SERVICE_UNAVAILABLE.value,
                        str(e),
                    ) from e
                except ConnectionError as e:
                    raise QueryError(
                        HTTPStatus.SERVICE_UNAVAILABLE.value,
                        str(e),
                    ) from e

        else:
            self.model = model
            self._client = None
            if not dry_run:
                key = os.getenv("OPENROUTER_API_KEY", "")
                if not key:
                    raise QueryError(
                        HTTPStatus.UNAUTHORIZED.value, "OPENROUTER_API_KEY is not set."
                    )
                # OPenrouter fallback resolution is done at `settings.py`
                self.fallback_models = self._resolve_openrouter_fallbacks(
                    key, fallback_models
                )
                self._client = httpx.Client(
                    base_url=OPENROUTER_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=httpx.Timeout(120.0, connect=30.0),
                )

    def _resolve_openrouter_fallbacks(
        self, api_key: str, fallback_models: Sequence[str] | None
    ) -> list[str]:
        """Builds up to 2 backup models for OpenRouter's native `models` failover array."""
        if fallback_models is not None:
            candidates = [m.strip() for m in fallback_models if m and m.strip()]
        else:
            env_val = os.getenv("OPENROUTER_FALLBACK_MODELS", "").strip()
            candidates = [m.strip() for m in env_val.split(",") if m.strip()]

        if candidates:
            resolved: list[str] = []
            for candidate in candidates:
                if candidate == self.model or candidate in resolved:
                    continue
                resolved.append(candidate)

                if len(resolved) >= _MAX_FALLBACK_MODELS:
                    break
            return resolved

        # Zero-latency default for :free models: let OpenRouter's free router pick a
        # healthy tool-capable endpoint server-side without an extra /models request.
        if self.model.endswith(":free") and self.model != "openrouter/free":
            return ["openrouter/free"]

        return []

    # ==========================
    # Public Query Functions
    # ==========================

    def query(
        self, messages: list[Message], tool_schemas: list[dict[str, object]]
    ) -> QueryResult:
        """
        Sends a query to the LLM provider.

        Args:
            messages (list[Message]): The messages to send.
            tool_schemas (list[dict]): The schemas of the tools available.

        Returns:
            QueryResult: The result of the query.
        """

        if self._client is None:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE, "No client established."
            )

        if self.provider == ProviderType.OLLAMA:
            return self._query_ollama(messages, tool_schemas)
        elif self.provider == ProviderType.OPENROUTER:
            return self._query_openrouter(messages, tool_schemas)
        else:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE, "Unsupported provider."
            )

    def fit_context(
        self,
        messages: list[Message],
        tool_schemas: list[dict[str, object]],
        pin_from: int | None = None,
    ) -> list[Message]:
        """
        Makes the conversation fit the context window: first shrinks old tool
        results, then, if that is not enough, replaces older history with an
        LLM-written summary (the task statement and a recent tail stay verbatim).

        Call this from the agent loop before `query` and keep the returned list as
        the working context, so shrunk messages and the summary persist instead of
        being redone every turn. Neither this nor `query` mutates the input list, so
        the loop can keep the full transcript separately for display or logging.

        Args:
            messages (list[Message]): The full conversation so far.
            tool_schemas (list[dict]): The schemas of the tools available.
            pin_from (int | None): Messages from this index on are never summarized
                (typically the start of the current turn).

        Returns:
            list[Message]: The conversation, shrunk/summarized if needed.
        """
        return self._context.fit(messages, tool_schemas, pin_from)

    # ==========================
    # Private Query Functions
    # ==========================

    def _summarize(self, instructions: str, text: str) -> str:
        """One-shot, tool-free chat used by the ContextCompressor to summarize history."""
        if self._client is None or self.provider != ProviderType.OLLAMA:
            return ""
        client = cast(Client, self._client)  # mypy only no runtime effect
        response = client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": text},
            ],
            think=False,
            stream=False,
            keep_alive=self._keep_alive,
            options={
                # Same num_ctx as every other call, or Ollama reloads the model.
                "num_ctx": self._context.context_length,
                "num_predict": self._context.summary_tokens,
                "temperature": 0.2,
            },
        )
        return response.message.content or ""

    def _query_ollama(
        self, messages: list[Message], tool_schemas: list[dict[str, object]]
    ) -> QueryResult:
        """
        Sends a query to the Ollama LLM provider.

        Args:
            messages (list[Message]): The messages to send.
            tool_schemas (list[dict]): The schemas of the tools available.

        Returns:
            QueryResult: The result of the query.
        """

        wire_messages = self._wire_messages(messages)

        import hashlib

        def _h(o: object) -> str:
            return hashlib.md5(
                json.dumps(o, sort_keys=True, default=str).encode()
            ).hexdigest()[:8]

        logger.debug(
            "tools %s msgs %s", _h(tool_schemas), [_h(m) for m in wire_messages]
        )

        # Use the Ollama client to send the message
        assert self._client is not None
        client = cast(
            Client, self._client
        )  # typechecker fix for mypy, no runtime effects

        try:
            stream: Iterator[ChatResponse] = client.chat(
                model=self.model,
                messages=wire_messages,
                tools=tool_schemas or None,
                stream=True,
                think=False,
                keep_alive=self._keep_alive,
                options={
                    "num_ctx": self._context.context_length,
                    "num_predict": self._context.output_reserve,
                },
            )

            # Collect the streamed response so it gets fully consumed and ready to be validated and returned.
            # This is necessary because the Ollama client streams the response in chunks.
            collector: list[ChatResponse] = list(stream)

        except ResponseError as e:
            status = (
                e.status_code
                if e.status_code > 0
                else HTTPStatus.INTERNAL_SERVER_ERROR.value
            )
            return QueryResult("", status, e.error, MessageRole.SYSTEM)
        except httpx.TimeoutException:
            return QueryResult(
                "",
                HTTPStatus.GATEWAY_TIMEOUT.value,
                "Ollama timed out.",
                MessageRole.SYSTEM,
            )

        except httpx.TransportError as e:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE.value, str(e), MessageRole.SYSTEM
            )

        except ConnectionError as e:
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE.value, str(e), MessageRole.SYSTEM
            )

        if not collector:
            return QueryResult(
                "",
                HTTPStatus.SERVICE_UNAVAILABLE.value,
                "Empty response from Ollama.",
                MessageRole.SYSTEM,
            )

        final = collector[-1]
        content = "".join(c.message.content or "" for c in collector)
        tool_calls = tuple(
            ToolCall(tc.function.name, dict(tc.function.arguments))
            for c in collector
            for tc in (c.message.tool_calls or ())
        )
        if not tool_calls and tool_schemas and "<" in content:
            content, tool_calls = _extract_xml_tool_calls(content, tool_schemas)

        return QueryResult(
            content,
            HTTPStatus.OK.value,
            "",
            MessageRole.HARNESS,
            tool_calls=tool_calls,
            thinking="".join(c.message.thinking or "" for c in collector) or None,
            prompt_tokens=final.prompt_eval_count or 0,
            completion_tokens=final.eval_count or 0,
            finish_reason=final.done_reason or "unknown",
        )

    def _query_openrouter(
        self, messages: list[Message], tool_schemas: list[dict[str, object]]
    ) -> QueryResult:
        """
        Sends a query to the OpenRouter LLM provider.
        Chat completions endpoint is used.

        Args:
            messages (list[Message]): The messages to send.
            tool_schemas (list[dict]): The schemas of the tools available.

        Returns:
            QueryResult: The result of the query.
        """
        if self._client is None:
            return QueryResult(
                "",
                HTTPStatus.SERVICE_UNAVAILABLE.value,
                "No client established.",
                MessageRole.SYSTEM,
            )

        client = cast(httpx.Client, self._client)  # mypy only, no runtime effect
        wire_messages = self._wire_messages_openrouter(messages)

        logger.debug(
            "tools %s msgs %s",
            self._short_hash(tool_schemas),
            [self._short_hash(m) for m in wire_messages],
        )

        # OpenRouter handles failover across `models` server-side within a single request.
        chain = [self.model, *self.fallback_models][:3]
        max_retries = 2
        last_error: QueryResult | None = None

        for attempt in range(max_retries + 1):
            payload: dict[str, object] = {
                "model": chain[0],
                "messages": wire_messages,
                "stream": False,
            }
            if len(chain) > 1:
                payload["models"] = chain
            if tool_schemas:
                payload["tools"] = tool_schemas
                payload["provider"] = {"require_parameters": True}

            try:
                response = client.post("/chat/completions", json=payload)
            except httpx.TimeoutException:
                last_error = QueryResult(
                    "",
                    HTTPStatus.GATEWAY_TIMEOUT.value,
                    "OpenRouter timed out.",
                    MessageRole.SYSTEM,
                )
                if attempt < max_retries:
                    time.sleep(self._openrouter_retry_delay(attempt, None))
                    continue
                return last_error
            except httpx.TransportError as e:
                return QueryResult(
                    "", HTTPStatus.SERVICE_UNAVAILABLE.value, str(e), MessageRole.SYSTEM
                )

            parsed = self._parse_openrouter_response(response)
            if isinstance(parsed, QueryResult):
                if (
                    parsed.err is not None
                    and parsed.err.error_code in self._RETRYABLE_STATUSES
                    and attempt < max_retries
                ):
                    time.sleep(self._openrouter_retry_delay(attempt, response.headers))
                    continue
                return parsed

            choice, usage = parsed
            message = choice.get("message") or {}
            content = message.get("content") or ""
            tool_calls = tuple(
                ToolCall(
                    (tc.get("function") or {}).get("name", ""),
                    self._parse_tool_args((tc.get("function") or {}).get("arguments")),
                    id=tc.get("id") or "",
                )
                for tc in (message.get("tool_calls") or ())
            )
            # If the model returned XML tool calls in the `content` field,
            # extract them into structured ToolCall objects.
            if not tool_calls and tool_schemas and "<" in content:
                content, tool_calls = _extract_xml_tool_calls(content, tool_schemas)

            if not content.strip() and not tool_calls:
                last_error = QueryResult(
                    "",
                    HTTPStatus.BAD_GATEWAY.value,
                    "Model returned empty content and no tool calls.",
                    MessageRole.SYSTEM,
                )
                # If the model returns an empty response, we should try again.
                if attempt < max_retries:
                    # Server-side `models` failover does not trigger on 200 OK empty
                    # completions, so rotate the chain manually on the next attempt.
                    if len(chain) > 1:
                        chain = chain[1:] + chain[:1]
                    time.sleep(self._openrouter_retry_delay(attempt, response.headers))
                    continue
                return last_error

            return QueryResult(
                content,
                HTTPStatus.OK.value,
                "",
                MessageRole.HARNESS,
                tool_calls=tool_calls,
                thinking=message.get("reasoning") or None,
                prompt_tokens=usage.get("prompt_tokens") or 0,
                completion_tokens=usage.get("completion_tokens") or 0,
                finish_reason=choice.get("finish_reason") or "unknown",
            )

        assert last_error is not None
        return last_error

    # ==================
    # Cleanup Functions
    # ==================

    def destroy(self) -> None:
        """
        Close the connection. Safe to call more than once.
        """
        assert self._client is not None
        self._client.close()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.destroy()

    # =======================
    # Static Helper Functions
    # =======================

    @staticmethod
    def _openrouter_retry_delay(attempt: int, headers: httpx.Headers | None) -> float:
        """Computes backoff seconds from Retry-After, X-RateLimit-Reset, or exponential backoff."""
        if headers is not None:
            retry_after = headers.get("retry-after")
            if retry_after:
                try:
                    # Retry-After can be a number of seconds or a HTTP date.
                    # We only handle the seconds case here.
                    delay = float(retry_after)
                    if delay > 0:
                        # Limit the delay to a maximum of 30 seconds to avoid excessively long waits.
                        return min(delay, 30.0)
                except ValueError:
                    pass
            # X-RateLimit-Reset is a timestamp in milliseconds when the rate limit resets.
            reset_ms = headers.get("x-ratelimit-reset")
            if reset_ms:
                try:
                    # Convert milliseconds to seconds and calculate the delay until the reset time.
                    delay = (float(reset_ms) / 1000.0) - time.time()
                    if delay > 0:
                        return min(delay, 30.0)
                except ValueError:
                    pass
        # Exponential backoff with a maximum of 15 seconds.
        return min(1.5 * (2**attempt), 15.0)

    @staticmethod
    def _parse_tool_args(raw_args: Any) -> dict[str, object]:
        """Decodes OpenRouter tool call arguments from a JSON string or dict."""
        if isinstance(raw_args, dict):
            return dict(raw_args)
        if isinstance(raw_args, str) and raw_args.strip():
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                logger.warning("Invalid tool arguments JSON from model: %r", raw_args)
        return {}

    @classmethod
    def _parse_openrouter_response(
        cls, response: httpx.Response
    ) -> tuple[dict[str, Any], dict[str, Any]] | QueryResult:
        """Validates an OpenRouter response and extracts `(choice, usage)` or an error `QueryResult`."""
        try:
            body: Any = response.json()
        except ValueError:
            body = None

        # http errors
        if response.status_code >= 400:
            return QueryResult(
                "",
                response.status_code,
                cls._openrouter_error_text(
                    body, response.text, response.status_code, response.headers
                ),
                MessageRole.SYSTEM,
            )

        if not isinstance(body, dict):
            return QueryResult(
                "",
                HTTPStatus.BAD_GATEWAY.value,
                "Invalid (non-JSON) response from OpenRouter.",
                MessageRole.SYSTEM,
            )

        # OpenRouter can return an error object with a 200 status
        if body.get("error"):
            err = body["error"]
            code = err.get("code") if isinstance(err, dict) else None
            status = (
                code
                if isinstance(code, int) and code >= 400
                else HTTPStatus.BAD_GATEWAY.value
            )
            return QueryResult(
                "",
                status,
                cls._openrouter_error_text(body, "", status),
                MessageRole.SYSTEM,
            )

        choices = body.get("choices") or []
        if not choices:
            return QueryResult(
                "",
                HTTPStatus.BAD_GATEWAY.value,
                "Empty response from OpenRouter.",
                MessageRole.SYSTEM,
            )

        choice = choices[0]
        if choice.get("error"):
            return QueryResult(
                "",
                HTTPStatus.BAD_GATEWAY.value,
                cls._openrouter_error_text({"error": choice["error"]}, ""),
                MessageRole.SYSTEM,
            )

        return choice, body.get("usage") or {}

    @staticmethod
    def _wire_messages(messages: list[Message]) -> list[dict[str, object]]:
        """
        Converts a list of Message objects to a list of wire messages for sending to the LLM provider.

        Args:
            messages (list[Message]): The messages to convert.

        Returns:
            list[dict[str, object]]: The converted wire messages.
        """
        wire_messages: list[dict[str, object]] = []
        for msg in messages:
            wire: dict[str, object] = {
                "role": WIRE_ROLE[msg.role],
                "content": msg.content,
            }
            if msg.tool_calls:
                wire["tool_calls"] = [
                    {"function": {"name": c.name, "arguments": c.arguments}}
                    for c in msg.tool_calls
                ]
            if msg.tool_name:
                wire["tool_name"] = msg.tool_name
            wire_messages.append(wire)
        return wire_messages

    @staticmethod
    def _short_hash(o: object) -> str:
        import hashlib

        return hashlib.md5(
            json.dumps(o, sort_keys=True, default=str).encode()
        ).hexdigest()[:8]

    @staticmethod
    def _openrouter_error_text(
        body: Any,
        fallback: str,
        status: int = 0,
        headers: Any = None,
    ) -> str:
        """Builds a readable error message from an OpenRouter error response."""
        detail = ""
        provider = ""
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or "")
                meta = err.get("metadata")
                if isinstance(meta, dict):
                    provider = str(meta.get("provider_name") or "")
            elif isinstance(err, str):
                detail = err
        detail = detail or (fallback or "")[:300] or "Unknown OpenRouter error."

        hint = OPENROUTER_STATUS_HINTS.get(status)
        if hint is None and status > 0:
            try:
                hint = HTTPStatus(status).phrase
            except ValueError:
                hint = None
        parts = [f"{hint}: {detail}" if hint else detail]
        if provider:
            parts.append(f"(upstream provider: {provider})")
        retry = headers.get("retry-after") if headers is not None else None
        if status == 429 and retry:
            parts.append(f"Retry-After: {retry}")
        return " ".join(parts)

    @staticmethod
    def _wire_messages_openrouter(messages: list[Message]) -> list[dict[str, object]]:
        """
        Converts Message objects to OpenAI/OpenRouter chat-completions messages.

        Differences from the Ollama wire format:
        - assistant tool_calls need an id, type="function", and arguments as a JSON string
        - tool results are role="tool" with a tool_call_id (not tool_name)
        """
        wire_messages: list[dict[str, object]] = []
        pending: list[tuple[str, str]] = []  # (tool name, call id) awaiting a result

        for i, msg in enumerate(messages):
            role = WIRE_ROLE[msg.role]

            if msg.tool_calls:
                pending = []
                calls: list[dict[str, object]] = []
                for j, c in enumerate(msg.tool_calls):
                    call_id = c.id or f"call_{i}_{j}"  # stable fallback id
                    pending.append((c.name, call_id))
                    calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                "arguments": json.dumps(c.arguments),
                            },
                        }
                    )
                wire_messages.append(
                    {"role": role, "content": msg.content or None, "tool_calls": calls}
                )
            elif role == "tool":
                call_id = msg.tool_call_id
                if not call_id:
                    for k, (name, cid) in enumerate(pending):
                        if name == msg.tool_name:
                            call_id = cid
                            del pending[k]
                            break
                wire_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": msg.content or "(no output)",
                    }
                )
            else:
                wire_messages.append({"role": role, "content": msg.content})

        return wire_messages


class SandBox:
    """
    A class to manage connections to a sandbox environment and send queries.

    API:
        query(url: str, message: Message) -> QueryResult: Sends a query to the sandbox server and returns the result.
        destroy() -> None: Closes the connection and stops the sandbox container if this instance started it.
    """

    def __init__(self):
        # Build and run the Docker container for the sandbox server if it's not already running or if a new instance is requested
        self._connection = self._establish_sandbox()

    def destroy(self) -> None:
        """
        Close the connection, then stop the container if this instance started it.
        """
        self._connection.close()

    def query(self, message: Message) -> QueryResult:
        """
        Sends a query to the sandbox server.

        Args:
            message (Message): The message to send.

        Returns:
            QueryResult: The result of the query.

        Raises:
            QueryError: If the sandbox server is unavailable or if there is an error in the request
            TimeoutError: If the request to the sandbox server times out
            HTTPClient.HTTPException: If there is an HTTP error in the request to the sandbox server
        """
        if not hasattr(self, "_connection"):
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE, "No connection established."
            )

        try:
            arguments = json.loads(message.content)
        except ValueError as e:
            return QueryResult(
                "",
                HTTPStatus.BAD_REQUEST.value,
                f"tool arguments are not valid JSON: {e}",
                MessageRole.SYSTEM,
            )
        payload: dict[str, object] = {"name": message.tool_name, "arguments": arguments}

        try:
            self._connection.request(
                "POST",
                "/execute",
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            response = self._connection.getresponse()
            text = response.read().decode("utf-8", errors="replace")
            if response.status >= 400:
                # keep the sandbox's own message, it is written for the model
                return QueryResult(
                    "", response.status, text or response.reason, MessageRole.SYSTEM
                )
            return QueryResult(
                text, response.status, response.reason, MessageRole.SYSTEM
            )
        except TimeoutError as e:
            self._connection.close()
            return QueryResult(
                "", HTTPStatus.GATEWAY_TIMEOUT.value, str(e), MessageRole.SYSTEM
            )
        except OSError as e:  # refused, reset, broken pipe
            self._connection.close()
            return QueryResult(
                "", HTTPStatus.SERVICE_UNAVAILABLE.value, str(e), MessageRole.SYSTEM
            )
        except HTTPClient.HTTPException as e:
            self._connection.close()
            return QueryResult(
                "", HTTPStatus.INTERNAL_SERVER_ERROR.value, str(e), MessageRole.SYSTEM
            )

    # ==========================
    # Static Helper functions
    # ==========================

    @staticmethod
    def _establish_sandbox() -> HTTPClient.HTTPConnection:
        """
        Establishes a connection to the sandbox server running on localhost at port 7868.

        Returns:
            HTTPClient.HTTPConnection: An HTTP connection object to the sandbox server.
        """

        host, port = SANDBOX_LOCAL_URL.replace("http://", "", 1).split(":", 1)
        h = HTTPClient.HTTPConnection(host, int(port), timeout=120)
        if not h:
            raise ConnectionError(
                f"Failed to establish connection to sandbox server at {SANDBOX_LOCAL_URL}"
            )
        return h
