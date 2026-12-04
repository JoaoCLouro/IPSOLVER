from unittest.mock import Mock

import pytest

from ipsolver.l1_connection_shell.provider import (
    Message,
    MessageRole,
    QueryResult,
    ToolCall,
)
from ipsolver.l3_loops.agentloop import AgentLoop


@pytest.mark.parametrize(
    "arguments,result,expected",
    [
        (
            {},
            QueryResult("## main\n?? init.txt", 200, "OK"),
            "## main\n?? init.txt",
        ),
        (
            {"initial_branch": "main"},
            QueryResult(
                "", 422, "unexpected arguments ['initial_branch']; expected []"
            ),
            "Error: tool 'git_status' failed (422): unexpected arguments ['initial_branch']; expected []",
        ),
    ],
)
def test_tool_results_preserve_success_and_errors(arguments, result, expected):
    registry = Mock()
    sandbox = Mock()
    sandbox.query.return_value = result
    response = Message(
        MessageRole.HARNESS, "", tool_calls=(ToolCall("git_status", arguments),)
    )
    history = []

    AgentLoop._execute_tools(response, registry, sandbox, history)

    assert history[-1].content == expected
    assert history[-1].tool_name == "git_status"


def test_unknown_tool_returns_error_without_contacting_sandbox():
    registry = Mock()
    registry.get.return_value = None
    sandbox = Mock()
    response = Message(
        MessageRole.HARNESS, "", tool_calls=(ToolCall("missing_tool", {}),)
    )

    messages = AgentLoop._execute_tools(response, registry, sandbox, [])

    assert "not found in the registry" in messages[-1].content
    sandbox.query.assert_not_called()


def test_agent_loop_can_complete_commit_and_verification_before_answering():
    from ipsolver.l2_tools.implementations import registry

    provider = Mock()
    provider.fit_context.side_effect = lambda messages, *args, **kwargs: messages
    sandbox = Mock()
    provider.query.side_effect = [
        QueryResult(
            "",
            200,
            "OK",
            role=MessageRole.HARNESS,
            tool_calls=(ToolCall("git_commit", {"message": "Test commit"}),),
            finish_reason="stop",
        ),
        QueryResult(
            "",
            200,
            "OK",
            role=MessageRole.HARNESS,
            tool_calls=(ToolCall("git_log", {"limit": 1}), ToolCall("git_status", {})),
            finish_reason="stop",
        ),
        QueryResult(
            "",
            200,
            "OK",
            role=MessageRole.HARNESS,
            tool_calls=(
                ToolCall(
                    "final_answer",
                    {"answer": "Committed abc123 by Test User; working tree is clean."},
                ),
            ),
            finish_reason="stop",
        ),
    ]
    sandbox.query.side_effect = [
        QueryResult("[main abc123] Test commit", 200, "OK"),
        QueryResult(
            "commit abc123\nAuthor: Test User <test@example.invalid>", 200, "OK"
        ),
        QueryResult("Working tree is clean.", 200, "OK"),
    ]
    loop = AgentLoop(provider, sandbox, registry)
    history = [Message(MessageRole.SYSTEM, loop.default_prompt)]
    # Snapshot each query before the loop appends more messages to its local list.
    snapshots = []
    responses = iter(provider.query.side_effect)

    def query(messages, schemas):
        snapshots.append(list(messages))
        return next(responses)

    provider.query.side_effect = query

    response = loop.run(
        "Commit staged work, show its author, and verify Git status.", history
    )

    assert "working tree is clean" in response.content
    assert [call.args[0].tool_name for call in sandbox.query.call_args_list] == [
        "git_commit",
        "git_log",
        "git_status",
    ]
    assert snapshots[1][-1].tool_name == "git_commit"
    assert [m.tool_name for m in snapshots[2] if m.role == MessageRole.SANDBOX] == [
        "git_commit",
        "git_log",
        "git_status",
    ]
    assert len(history) == 1


def test_conversational_prompt_runs_single_query_without_tools():
    from ipsolver.l2_tools.implementations import registry

    provider = Mock()
    provider.fit_context.side_effect = lambda messages, *args, **kwargs: messages
    snapshots = []

    def query(messages, schemas):
        snapshots.append((list(messages), list(schemas)))
        return QueryResult(
            "4", 200, "OK", role=MessageRole.HARNESS, finish_reason="stop"
        )

    provider.query.side_effect = query
    sandbox = Mock()
    loop = AgentLoop(provider, sandbox, registry)

    response = loop.run("What is 2+2?", [])

    assert response.content == "4"
    assert provider.query.call_count == 1
    sent_messages, sent_schemas = snapshots[0]
    assert sent_schemas == []
    assert [m.role for m in sent_messages] == [MessageRole.SYSTEM, MessageRole.USER]


def test_plain_text_answer_after_tool_execution_exits_without_extra_nudge():
    from ipsolver.l2_tools.implementations import registry

    provider = Mock()
    provider.fit_context.side_effect = lambda messages, *args, **kwargs: messages
    provider.query.side_effect = [
        QueryResult(
            "",
            200,
            "OK",
            role=MessageRole.HARNESS,
            tool_calls=(ToolCall("git_status", {}),),
            finish_reason="stop",
        ),
        QueryResult(
            "Working tree is clean.",
            200,
            "OK",
            role=MessageRole.HARNESS,
            finish_reason="stop",
        ),
    ]
    sandbox = Mock()
    sandbox.query.return_value = QueryResult("## main", 200, "OK")
    loop = AgentLoop(provider, sandbox, registry)

    response = loop.run("Check git status", [])

    assert response.content == "Working tree is clean."
    assert provider.query.call_count == 2


def test_consecutive_duplicate_tool_batch_breaks_loop():
    from ipsolver.l2_tools.implementations import registry

    provider = Mock()
    provider.fit_context.side_effect = lambda messages, *args, **kwargs: messages
    duplicate_call = QueryResult(
        "",
        200,
        "OK",
        role=MessageRole.HARNESS,
        tool_calls=(ToolCall("git_status", {}),),
        finish_reason="stop",
    )
    provider.query.side_effect = [
        duplicate_call,
        duplicate_call,
        QueryResult(
            "Stopped: working tree is on main.",
            200,
            "OK",
            role=MessageRole.HARNESS,
            finish_reason="stop",
        ),
    ]
    sandbox = Mock()
    sandbox.query.return_value = QueryResult("## main", 200, "OK")
    loop = AgentLoop(provider, sandbox, registry, max_iterations=16)

    response = loop.run("Check git status", [])

    assert response.content == "Stopped: working tree is on main."
    assert sandbox.query.call_count == 1
    assert provider.query.call_count == 3
    assert provider.query.call_args_list[-1].args[1] == []


def test_nudge_happens_at_most_once_before_tools_run():
    from ipsolver.l2_tools.implementations import registry

    provider = Mock()
    provider.fit_context.side_effect = lambda messages, *args, **kwargs: messages
    provider.query.side_effect = [
        QueryResult(
            "Let me think.",
            200,
            "OK",
            role=MessageRole.HARNESS,
            finish_reason="stop",
        ),
        QueryResult(
            "Here is the direct answer.",
            200,
            "OK",
            role=MessageRole.HARNESS,
            finish_reason="stop",
        ),
    ]
    sandbox = Mock()
    loop = AgentLoop(provider, sandbox, registry)

    response = loop.run("Check git status", [])

    assert response.content == "Here is the direct answer."
    assert provider.query.call_count == 2
