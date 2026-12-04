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
