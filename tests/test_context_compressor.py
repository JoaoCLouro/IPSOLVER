# pyright: reportPrivateUsage=false
"""
Unit tests for ContextCompressor.

No model, no Ollama, no network: LLMLingua is replaced by FakeLingua (4 chars per
token, "compression" = truncation) and the summarizer by a recording stub. Tests
that need no model mark the compressor as "load failed", which makes it use the
pessimistic 2-chars-per-token estimate and head+tail truncation.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import threading
import time
import types
from typing import Any, cast

import pytest

from ipsolver.l1_connection_shell.provider import (
    ContextCompressor,
    Message,
    MessageRole,
    ToolCall,
)

R = MessageRole
CTX = 8192
OUT = 1024
HEADER = ContextCompressor._SUMMARY_HEADER
MARKER = ContextCompressor._TRUNCATION_MARKER
FLOOR = ContextCompressor._MIN_MESSAGE_TOKENS


# --------------------------------------------------------------------------- fakes


class FakeLingua:
    """Stands in for llmlingua.PromptCompressor."""

    def __init__(self) -> None:
        self.compress_calls: list[dict[str, Any]] = []

    def get_token_length(self, text: str) -> int:
        return len(text) // 4

    def compress_prompt(
        self, context: list[str], target_token: int, **kwargs: Any
    ) -> dict[str, str]:
        self.compress_calls.append({"target": target_token, **kwargs})
        return {"compressed_prompt": context[0][: target_token * 4]}


class Summarizer:
    """Records every call; replies SUMMARY#<n>."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def __call__(self, instructions: str, text: str) -> str:
        self.calls.append((instructions, text))
        return f"SUMMARY#{len(self.calls)}"

    @property
    def prompts(self) -> list[str]:
        return [text for _, text in self.calls]


# ------------------------------------------------------------------------ builders


def msg(
    role: MessageRole,
    chars: int,
    name: str | None = None,
    calls: tuple[ToolCall, ...] = (),
    tag: str = "",
) -> Message:
    """A message of `chars` characters, marked '<tag...>' so head/tail are visible."""
    body = tag + "x" * max(chars - len(tag) - 2, 0)
    return Message(role, f"<{body}>", tool_name=name, tool_calls=calls)


def call(name: str = "f", **args: object) -> ToolCall:
    return ToolCall(name, dict(args))


def convo(
    turns: int, asst: int = 2000, tool: int = 200, task: int = 600
) -> list[Message]:
    """system, task, then `turns` x (assistant tool call, tool result)."""
    out = [msg(R.SYSTEM, 100), msg(R.USER, task)]
    for i in range(turns):
        out.append(msg(R.HARNESS, asst, calls=(call("f", i=i),)))
        out.append(msg(R.SANDBOX, tool, "f"))
    return out


def tagged_convo(turns: int) -> list[Message]:
    """Like convo(), but every message carries a unique @NNNN@ tag."""
    out: list[Message] = [
        msg(R.SYSTEM, 100, tag="@0000@"),
        msg(R.USER, 600, tag="@0001@"),
    ]
    for i in range(turns):
        out.append(
            msg(R.HARNESS, 3000, calls=(call("f", i=i),), tag=f"@{2 * i + 2:04d}@")
        )
        out.append(msg(R.SANDBOX, 200, "f", tag=f"@{2 * i + 3:04d}@"))
    return out


def make(
    summarizer: Summarizer | None = None,
    lingua: FakeLingua | None = None,
    ctx: int = CTX,
    out: int = OUT,
) -> ContextCompressor:
    c = ContextCompressor(ctx, out, summarizer)
    if lingua is None:
        c._load_failed = True  # estimate + truncation, never touches a model
    else:
        c._compressor = cast(Any, lingua)
    return c


def est_total(c: ContextCompressor, messages: list[Message]) -> int:
    return sum(c._estimate_text(m.content) + c._overhead(m) for m in messages)


def summaries(messages: list[Message]) -> list[Message]:
    return [m for m in messages if m.summary]


def tail_len(out: list[Message]) -> int:
    """Length of the verbatim tail in a result shaped [system, task, summary, *tail]."""
    assert out[2].summary
    return len(out) - 3


# ------------------------------------------------------------------------ config


class TestConfig:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("CONTEXT_LENGTH", raising=False)
        monkeypatch.delenv("MAX_TOKENS", raising=False)
        c = ContextCompressor.from_env()
        assert c.context_length == 8192
        assert c.output_reserve == 2048

    @pytest.mark.parametrize("bad", ["abc", "-5", "0", ""])
    def test_invalid_env_falls_back(
        self, monkeypatch: pytest.MonkeyPatch, bad: str
    ) -> None:
        monkeypatch.setenv("CONTEXT_LENGTH", bad)
        monkeypatch.setenv("MAX_TOKENS", bad)
        c = ContextCompressor.from_env()
        assert (c.context_length, c.output_reserve) == (8192, 2048)

    def test_output_reserve_is_capped_at_a_quarter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONTEXT_LENGTH", "4096")
        monkeypatch.setenv("MAX_TOKENS", "4096")
        assert ContextCompressor.from_env().output_reserve == 1024

    def test_small_max_tokens_is_respected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONTEXT_LENGTH", "8192")
        monkeypatch.setenv("MAX_TOKENS", "256")
        assert ContextCompressor.from_env().output_reserve == 256

    def test_summarizer_is_passed_through(self) -> None:
        s = Summarizer()
        assert ContextCompressor.from_env(s)._summarizer is s

    @pytest.mark.parametrize(
        ("ctx", "expected"), [(8192, 512), (2048, 256), (800, 100)]
    )
    def test_summary_tokens(self, ctx: int, expected: int) -> None:
        assert ContextCompressor(ctx, 0).summary_tokens == expected


# ------------------------------------------------------------------------ budget


class TestBudget:
    def test_formula(self) -> None:
        c = make()
        # (8192 - 1024) * 0.85, minus the estimate for the "[]" schema (1 token)
        assert c._input_budget([]) == int((CTX - OUT) * 0.85) - 1

    def test_schemas_reduce_the_budget(self) -> None:
        c = make()
        schemas: list[dict[str, object]] = [
            {"type": "function", "function": {"name": "f", "description": "d" * 4000}}
        ]
        expected_cost = math.ceil(len(json.dumps(schemas)) / 2)
        assert c._input_budget([]) - c._input_budget(schemas) == expected_cost - 1

    def test_budget_never_drops_below_the_floor(self) -> None:
        c = make(ctx=256, out=64)
        huge: list[dict[str, object]] = [{"x": "y" * 100_000}]
        assert c._input_budget(huge) == FLOOR

    def test_estimate_rounds_up_and_is_pessimistic(self) -> None:
        c = make()
        assert c._estimate_text("a" * 10) == 5
        assert c._estimate_text("a" * 11) == 6
        assert c._estimate_text("") == 0

    def test_overhead_includes_tool_call_payloads(self) -> None:
        c = make()
        plain = msg(R.HARNESS, 10)
        with_call = msg(R.HARNESS, 10, calls=(call("search", q="hello"),))
        payload = "search" + json.dumps({"q": "hello"})
        assert c._overhead(plain) == c._PER_MESSAGE_OVERHEAD
        assert c._overhead(with_call) == c._PER_MESSAGE_OVERHEAD + c._estimate_text(
            payload
        )


# ---------------------------------------------------------------------- fast path


class TestFastPath:
    def test_fitting_conversation_is_returned_untouched_without_loading_anything(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        s = Summarizer()
        c = ContextCompressor(CTX, OUT, s)  # nothing preloaded, nothing marked failed

        def boom() -> None:
            raise AssertionError("the model must not be loaded on the fast path")

        monkeypatch.setattr(c, "_load", boom)
        messages = convo(2)
        assert c.fit(messages, []) is messages
        assert s.calls == []

    def test_pessimistic_estimate_triggers_the_precise_check_which_can_accept(
        self,
    ) -> None:
        lingua, s = FakeLingua(), Summarizer()
        c = make(s, lingua)
        budget = c._input_budget([])
        # chars/2 > budget (estimate says "might not fit") but chars/4 < budget (it does).
        messages = [msg(R.USER, 3 * budget)]
        assert est_total(c, messages) > budget
        assert c.fit(messages, []) is messages
        assert lingua.compress_calls == [] and s.calls == []

    def test_empty_conversation(self) -> None:
        messages: list[Message] = []
        assert make().fit(messages, []) is messages


# ------------------------------------------------------- stage 1: tool-result shrinking


class TestShrinkToolResults:
    @staticmethod
    def tool_heavy() -> list[Message]:
        out = [msg(R.USER, 600)]
        for i in range(6):
            out.append(msg(R.HARNESS, 200, calls=(call("f", i=i),)))
            out.append(msg(R.SANDBOX, 9000, "f", tag=f"@{i}@"))
        return out

    def test_only_tool_results_are_touched_oldest_first_and_it_stops_when_it_fits(
        self,
    ) -> None:
        lingua, s = FakeLingua(), Summarizer()
        c = make(s, lingua)
        messages = self.tool_heavy()
        sizes = [len(m.content) for m in messages]
        out = c.fit(messages, [])

        assert out is not messages and len(out) == len(messages)
        for before, after in zip(messages, out, strict=True):
            if before.role is not R.SANDBOX:
                assert after is before  # users and assistants: same object
        sandbox_idx = [i for i, m in enumerate(messages) if m.role is R.SANDBOX]
        assert out[sandbox_idx[0]].compressed  # oldest shrunk
        assert out[sandbox_idx[-1]] is messages[sandbox_idx[-1]]  # newest left alone
        precise = sum(c._count(m.content) + c._overhead(m) for m in out)
        assert precise <= c._input_budget([])
        assert s.calls == []  # shrinking alone was enough
        assert not summaries(out)
        # inputs are never mutated
        assert [len(m.content) for m in messages] == sizes
        assert not any(m.compressed for m in messages)

    def test_shrunk_message_keeps_its_identity_fields(self) -> None:
        c = make(None, FakeLingua())
        messages = self.tool_heavy()
        out = c.fit(messages, [])
        i = next(i for i, m in enumerate(out) if m.compressed)
        assert out[i].role is R.SANDBOX
        assert out[i].tool_name == "f"
        assert out[i] is not messages[i]

    def test_shrinks_only_by_the_overflow(self) -> None:
        lingua = FakeLingua()
        c = make(None, lingua)
        budget = c._input_budget([])
        user = msg(R.USER, 400)  # 100 tokens
        n_tokens = budget + 384
        tool = msg(R.SANDBOX, 4 * n_tokens, "f")
        # overflow = 100 + n_tokens + 2 * overhead(8) - budget = 500
        c.fit([user, tool], [])
        assert lingua.compress_calls[0]["target"] == n_tokens - 500

    def test_never_shrinks_below_the_floor(self) -> None:
        lingua = FakeLingua()
        c = make(None, lingua)
        c.fit(self.tool_heavy(), [])
        assert lingua.compress_calls
        assert all(k["target"] >= FLOOR for k in lingua.compress_calls)
        assert lingua.compress_calls[0]["target"] == FLOOR

    def test_digits_and_line_breaks_are_force_kept(self) -> None:
        lingua = FakeLingua()
        make(None, lingua).fit(self.tool_heavy(), [])
        for kwargs in lingua.compress_calls:
            assert kwargs["force_reserve_digit"] is True
            assert kwargs["drop_consecutive"] is True
            assert "\n" in kwargs["force_tokens"]

    def test_is_idempotent(self) -> None:
        lingua = FakeLingua()
        c = make(None, lingua)
        once = c.fit(self.tool_heavy(), [])
        calls_after_first = len(lingua.compress_calls)
        twice = c.fit(once, [])
        assert len(lingua.compress_calls) == calls_after_first
        assert all(a is b for a, b in zip(once, twice, strict=True))

    def test_an_already_shrunk_message_is_not_shrunk_again_later(self) -> None:
        lingua, s = FakeLingua(), Summarizer()
        c = make(s, lingua)
        budget = c._input_budget([])
        tool = msg(R.SANDBOX, 4 * (budget + 384), "f")
        first = c.fit([msg(R.USER, 400), tool], [])
        assert first[1].compressed and len(lingua.compress_calls) == 1

        # More overflow arrives; the shrunk result is above the floor, so only the
        # "never shrink twice" rule keeps it from being compressed again.
        later = first + [msg(R.HARNESS, 4000, calls=(call(),))]
        out = c.fit(later, [])
        assert len(lingua.compress_calls) == 1
        assert summaries(out)

    def test_truncation_fallback_when_the_model_cannot_load(self) -> None:
        out = make(None, None).fit(self.tool_heavy(), [])
        shrunk = next(m for m in out if m.compressed)
        assert MARKER in shrunk.content
        assert shrunk.content.startswith("<") and shrunk.content.endswith(">")

    def test_truncation_fallback_when_compression_raises(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        class Boom(FakeLingua):
            def compress_prompt(self, *a: Any, **k: Any) -> dict[str, str]:
                raise RuntimeError("boom")

        caplog.set_level(logging.ERROR)
        out = make(None, Boom()).fit(self.tool_heavy(), [])
        assert MARKER in next(m for m in out if m.compressed).content
        assert "compression failed" in caplog.text

    def test_empty_compression_result_falls_back_to_truncation(self) -> None:
        class Empty(FakeLingua):
            def compress_prompt(self, *a: Any, **k: Any) -> dict[str, str]:
                return {"compressed_prompt": "   "}

        out = make(None, Empty()).fit(self.tool_heavy(), [])
        assert MARKER in next(m for m in out if m.compressed).content

    def test_a_result_that_saves_nothing_is_discarded(self) -> None:
        class Grows(FakeLingua):
            def compress_prompt(
                self, context: list[str], target_token: int, **k: Any
            ) -> dict[str, str]:
                if "FIRST" in context[0]:
                    return {"compressed_prompt": context[0] + "more"}
                return {"compressed_prompt": context[0][: target_token * 4]}

        budget = make()._input_budget([])
        user = msg(R.USER, 400)
        tool1 = msg(R.SANDBOX, 4 * 600, "f", tag="FIRST")
        tool2 = msg(R.SANDBOX, 4 * budget, "f", tag="SECOND")
        messages = [user, tool1, tool2]
        out = make(None, Grows()).fit(messages, [])
        assert out[1] is tool1 and not out[1].compressed
        assert out[2].compressed

    def test_failing_token_count_degrades_to_the_estimate(self) -> None:
        class BadCount(FakeLingua):
            def get_token_length(self, text: str) -> int:
                raise RuntimeError("tokenizer down")

        out = make(None, BadCount()).fit(self.tool_heavy(), [])
        assert any(m.compressed for m in out)  # did not crash, still shrank


class TestTruncate:
    def test_short_text_is_unchanged(self) -> None:
        c = make()
        assert c._truncate("short", 1000) == "short"

    def test_keeps_head_and_tail_within_the_budget(self) -> None:
        c = make()
        text = "<" + "m" * 5000 + ">"
        out = c._truncate(text, 100)
        max_chars = int(100 * c._FAST_CHARS_PER_TOKEN)
        keep = max_chars - len(MARKER)
        head = keep * 2 // 3
        assert len(out) <= max_chars
        assert out == text[:head] + MARKER + text[len(text) - (keep - head) :]
        assert out.startswith("<") and out.endswith(">")

    def test_tiny_target_leaves_only_the_marker(self) -> None:
        assert make()._truncate("z" * 500, 1) == MARKER


# ------------------------------------------------------- stage 2: summarization


class TestSummarization:
    def test_task_and_tail_stay_verbatim_and_a_summary_is_inserted(self) -> None:
        s = Summarizer()
        c = make(s)
        messages = convo(30)
        n = len(messages)
        out = c.fit(messages, [])

        assert out[0] is messages[0] and out[1] is messages[1]
        summary = out[2]
        assert summary.summary and summary.compressed
        assert summary.role is R.USER and summary.tool_name is None
        assert summary.content.startswith(HEADER)
        tail = out[3:]
        assert all(a is b for a, b in zip(tail, messages[-len(tail) :], strict=True))
        assert out[-1] is messages[-1]
        assert len(out) < n
        assert est_total(c, out) <= c._input_budget([])
        # the caller's list is untouched
        assert len(messages) == n and not summaries(messages)

    @pytest.mark.parametrize("turns", range(12, 40))
    def test_the_tail_never_starts_with_an_orphaned_tool_result(
        self, turns: int
    ) -> None:
        out = make(Summarizer()).fit(convo(turns), [])
        assert out[3].role is not R.SANDBOX

    @pytest.mark.parametrize("turns", range(12, 30))
    def test_parallel_tool_calls_are_never_split(self, turns: int) -> None:
        messages = [msg(R.SYSTEM, 100), msg(R.USER, 600)]
        for i in range(turns):
            messages.append(
                msg(R.HARNESS, 2500, calls=(call("a", i=i), call("b", i=i)))
            )
            messages += [msg(R.SANDBOX, 100, "a"), msg(R.SANDBOX, 100, "b")]
        out = make(Summarizer()).fit(messages, [])
        assert out[3].role is not R.SANDBOX
        # every kept tool result is preceded, within the tail, by its assistant call
        tail = out[3:]
        for i, m in enumerate(tail):
            if m.role is R.SANDBOX:
                j = i
                while j >= 0 and tail[j].role is R.SANDBOX:
                    j -= 1
                assert j >= 0 and tail[j].tool_calls

    def test_no_repeat_work_on_the_next_turn(self) -> None:
        s = Summarizer()
        c = make(s)
        out = c.fit(convo(30), [])
        calls_so_far = len(s.calls)
        nxt = out + [msg(R.HARNESS, 2000, calls=(call(),)), msg(R.SANDBOX, 200, "f")]
        out2 = c.fit(nxt, [])
        assert len(s.calls) == calls_so_far
        assert out2[2] is out[2]

    def test_an_existing_summary_is_folded_in_not_stacked(self) -> None:
        s = Summarizer()
        c = make(s)
        out = c.fit(convo(30), [])
        old_summary = out[2].content.removeprefix(HEADER)
        s.calls.clear()

        grown = list(out)
        for i in range(40):
            grown += [
                msg(R.HARNESS, 2000, calls=(call(i=i),)),
                msg(R.SANDBOX, 200, "f"),
            ]
        out2 = c.fit(grown, [])

        assert s.calls, "the new overflow must be summarized"
        assert f"EXISTING SUMMARY:\n{old_summary}" in s.prompts[0]
        assert len(summaries(out2)) == 1

    def test_every_summarized_message_is_sent_exactly_once_and_the_tail_never(
        self,
    ) -> None:
        s = Summarizer()
        c = make(s)
        messages = tagged_convo(200)
        out = c.fit(messages, [])
        cut = len(messages) - tail_len(out)

        assert len(s.calls) > 1, "a large history needs several rounds"
        for i in range(2, cut):
            hits = sum(f"@{i:04d}@" in p for p in s.prompts)
            assert hits == 1, f"message {i} was sent {hits} times"
        for i in range(cut, len(messages)):
            assert not any(f"@{i:04d}@" in p for p in s.prompts)

    def test_each_round_stays_within_the_size_limit(self) -> None:
        s = Summarizer()
        c = make(s)
        c.fit(tagged_convo(200), [])
        limit = max((c.context_length - c.summary_tokens) // 2, 256)
        for prompt in s.prompts:
            assert len(prompt) / c._FAST_CHARS_PER_TOKEN <= limit + 500

    def test_the_prompt_labels_roles_and_uses_the_instructions(self) -> None:
        s = Summarizer()
        make(s).fit(convo(30), [])
        instructions, prompt = s.calls[0]
        assert instructions == ContextCompressor.SUMMARY_INSTRUCTIONS
        assert "ASSISTANT: " in prompt
        assert "TOOL RESULT (f): " in prompt
        assert f"ASSISTANT TOOL CALLS: f({json.dumps({'i': 0})})" in prompt

    def test_a_single_huge_message_is_capped_in_the_prompt(self) -> None:
        s = Summarizer()
        messages = convo(30)
        messages[3] = msg(R.HARNESS, 400_000, calls=(call(),))
        make(s).fit(messages, [])
        limit = max((CTX - ContextCompressor(CTX, OUT).summary_tokens) // 2, 256)
        assert any(MARKER in p for p in s.prompts)
        assert max(len(p) for p in s.prompts) / 2 <= limit + 500

    @pytest.mark.parametrize(
        "summarizer",
        [
            None,
            lambda i, t: (_ for _ in ()).throw(RuntimeError("down")),
            lambda i, t: "",
            lambda i, t: "   \n",
        ],
        ids=["none", "raises", "empty", "blank"],
    )
    def test_failed_summarization_leaves_an_omission_note(
        self, summarizer: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        c = ContextCompressor(CTX, OUT, summarizer)
        c._load_failed = True
        messages = convo(30)
        out = c.fit(messages, [])
        n_omitted = len(messages) - tail_len(out) - 2
        assert out[2].summary
        assert f"{n_omitted} earlier messages were omitted" in out[2].content
        assert est_total(c, out) <= c._input_budget([])

    def test_a_failure_in_a_later_round_discards_the_partial_summary(self) -> None:
        count = 0

        def flaky(instructions: str, text: str) -> str:
            nonlocal count
            count += 1
            if count == 2:
                raise RuntimeError("down")
            return "PARTIAL"

        c = ContextCompressor(CTX, OUT, flaky)
        c._load_failed = True
        out = c.fit(convo(200), [])
        assert count == 2
        assert "omitted" in out[2].content and "PARTIAL" not in out[2].content

    def test_shrinking_alone_is_preferred_over_summarizing(self) -> None:
        s = Summarizer()
        out = make(s, FakeLingua()).fit(TestShrinkToolResults.tool_heavy(), [])
        assert s.calls == [] and not summaries(out)

    def test_warns_when_even_summarizing_cannot_make_it_fit(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        messages = [
            msg(R.USER, 40_000),  # the task alone is far over budget
            msg(R.HARNESS, 2000, calls=(call(),)),
            msg(R.SANDBOX, 200, "f"),
            msg(R.HARNESS, 2000, calls=(call(),)),
            msg(R.SANDBOX, 200, "f"),
            msg(R.HARNESS, 100),
        ]
        out = make(Summarizer()).fit(messages, [])
        assert len(summaries(out)) == 1
        assert "over budget after summarizing" in caplog.text

    def test_nothing_to_summarize_returns_the_messages_and_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        messages = [msg(R.USER, 40_000), msg(R.HARNESS, 100)]
        out = make(Summarizer()).fit(messages, [])
        assert [m.content for m in out] == [m.content for m in messages]
        assert "Nothing left to summarize" in caplog.text


class TestPinFrom:
    @staticmethod
    def history_then_turn(
        pairs: int = 20, task: int = 200
    ) -> tuple[list[Message], int]:
        messages: list[Message] = []
        for _ in range(pairs):
            messages += [msg(R.USER, 1500), msg(R.HARNESS, 1500)]
        turn_start = len(messages)
        messages += [
            msg(R.SYSTEM, 300),
            msg(R.USER, task, tag="@TASK@"),
            msg(R.SYSTEM, 40),
        ]
        return messages, turn_start

    def test_the_pinned_suffix_survives_verbatim_with_the_same_length(self) -> None:
        s = Summarizer()
        messages, pin = self.history_then_turn()
        out = make(s).fit(messages, [], pin_from=pin)
        suffix = len(messages) - pin
        assert all(
            a is b for a, b in zip(out[-suffix:], messages[-suffix:], strict=True)
        )
        new_pin = len(out) - suffix
        assert summaries(out) and out.index(summaries(out)[0]) < new_pin
        assert new_pin < pin  # history really shrank

    def test_the_pinned_suffix_counts_against_the_tail_allowance(self) -> None:
        c = make(Summarizer())
        messages, pin = self.history_then_turn(task=3000)
        out = c.fit(messages, [], pin_from=pin)
        # Summarize down to the hysteresis target, with the pinned turn included.
        assert est_total(c, out) <= int(
            c._input_budget([]) * c._SUMMARY_TARGET_FRACTION
        )

    def test_tool_results_in_the_pinned_turn_can_still_shrink(self) -> None:
        lingua = FakeLingua()
        messages, pin = self.history_then_turn(2)
        messages += [msg(R.HARNESS, 200, calls=(call(),)), msg(R.SANDBOX, 80_000, "f")]
        out = make(Summarizer(), lingua).fit(messages, [], pin_from=pin)
        assert out[-1].compressed and len(out[-1].content) < 80_000
        assert len(out) == len(messages)  # nothing summarized, nothing dropped

    @pytest.mark.parametrize("pin", [0, 1, 2])
    def test_a_pin_at_or_before_the_task_leaves_nothing_to_summarize(
        self, pin: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        s = Summarizer()
        out = make(s).fit(convo(40), [], pin_from=pin)
        assert not summaries(out) and s.calls == []
        assert "Nothing left to summarize" in caplog.text

    def test_a_pin_past_the_end_behaves_like_no_pin(self) -> None:
        a = make(Summarizer()).fit(convo(30), [], pin_from=10**6)
        b = make(Summarizer()).fit(convo(30), [], pin_from=None)
        assert [m.summary for m in a] == [m.summary for m in b]
        assert len(a) == len(b)


class TestHeadEnd:
    def test_after_system_and_first_user(self) -> None:
        assert (
            ContextCompressor._head_end(
                [msg(R.SYSTEM, 5), msg(R.USER, 5), msg(R.HARNESS, 5)]
            )
            == 2
        )

    def test_skips_summary_messages(self) -> None:
        s = Message(R.USER, HEADER + "x", summary=True)
        assert ContextCompressor._head_end([msg(R.SYSTEM, 5), s, msg(R.USER, 5)]) == 3

    def test_without_a_user_message_only_leading_system_messages_are_kept(self) -> None:
        messages = [msg(R.SYSTEM, 5), msg(R.SYSTEM, 5), msg(R.HARNESS, 5)]
        assert ContextCompressor._head_end(messages) == 2

    def test_empty(self) -> None:
        assert ContextCompressor._head_end([]) == 0


# ------------------------------------------------------------------------ loading


def install_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda: bool = False,
    ctor: Any = None,
) -> dict[str, Any]:
    """Fake `torch`, `tqdm`, `transformers`, and `llmlingua` modules."""
    seen: dict[str, Any] = {"count": 0}

    class Compressor:
        def __init__(self, **kwargs: Any) -> None:
            seen["count"] += 1
            seen.update(kwargs)
            if ctor is not None:
                ctor()

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda)  # type: ignore[attr-defined]

    tqdm = types.ModuleType("tqdm")
    tqdm.tqdm = types.SimpleNamespace(set_lock=lambda lock: None)  # type: ignore[attr-defined]

    transformers = types.ModuleType("transformers")
    transformers.utils = types.SimpleNamespace(  # type: ignore[attr-defined]
        logging=types.SimpleNamespace(disable_progress_bar=lambda: None)
    )

    llmlingua = types.ModuleType("llmlingua")
    llmlingua.PromptCompressor = Compressor  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "tqdm", tqdm)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "llmlingua", llmlingua)
    return seen


class TestLoading:
    @pytest.mark.parametrize(("cuda", "device"), [(True, "cuda"), (False, "cpu")])
    def test_device_comes_from_torch(
        self, monkeypatch: pytest.MonkeyPatch, cuda: bool, device: str
    ) -> None:
        seen = install_stubs(monkeypatch, cuda=cuda)
        c = ContextCompressor(CTX, OUT, enable_llmlingua=True)
        assert c._load() is not None
        assert seen["device_map"] == device
        assert seen["use_llmlingua2"] is True
        assert "llmlingua-2" in seen["model_name"]

    def test_the_model_loads_lazily_and_only_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen = install_stubs(monkeypatch)
        c = ContextCompressor(CTX, OUT, enable_llmlingua=True)
        assert seen["count"] == 0
        first = c._load()
        assert c._load() is first and seen["count"] == 1

    def test_concurrent_loads_construct_one_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen = install_stubs(monkeypatch, ctor=lambda: time.sleep(0.05))
        c = ContextCompressor(CTX, OUT, enable_llmlingua=True)
        barrier = threading.Barrier(8)
        results: list[object] = []

        def worker() -> None:
            barrier.wait()
            results.append(c._load())

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert seen["count"] == 1
        assert len(results) == 8 and len({id(r) for r in results}) == 1

    def test_a_failed_load_is_remembered_and_truncation_takes_over(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def explode() -> None:
            raise OSError("no network")

        seen = install_stubs(monkeypatch, ctor=explode)
        caplog.set_level(logging.ERROR)
        c = ContextCompressor(CTX, OUT, enable_llmlingua=True)
        assert c._load() is None and c._load() is None and c._load() is None
        assert seen["count"] == 1 and c._load_failed
        out = c.fit(TestShrinkToolResults.tool_heavy(), [])
        assert MARKER in next(m for m in out if m.compressed).content

    def test_a_missing_package_is_handled_like_a_failed_load(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "llmlingua", None)  # import raises ImportError
        c = ContextCompressor(CTX, OUT, enable_llmlingua=True)
        assert c._load() is None and c._load_failed

    def test_disabled_by_default_skips_loading(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen = install_stubs(monkeypatch)
        c = ContextCompressor(CTX, OUT)
        assert c._load() is None
        assert seen["count"] == 0 and not c._load_failed

    def test_token_counts_fall_back_to_the_estimate_without_a_model(self) -> None:
        c = make()
        assert c._count("a" * 101) == c._estimate_text("a" * 101) == 51
