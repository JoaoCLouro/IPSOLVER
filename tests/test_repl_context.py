from unittest.mock import Mock

from ipsolver.defaults import ToolType
from ipsolver.l1_connection_shell.provider import MessageRole, QueryResult, ToolCall
from ipsolver.l2_tools.registry import ToolRegistry
from ipsolver.l3_loops import repl
from ipsolver.l3_loops.agentloop import AgentLoop
from ipsolver.l4_memory.memory_store import MemoryStore


def test_repl_sends_input_once_with_saved_context(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data" / "memory.json"
    store = MemoryStore(str(path))
    store.remember("Existing", "Keep this record")
    original_file = path.read_bytes()
    loader = Mock(return_value="Old assistant claim")
    saver = Mock()
    monkeypatch.setattr(repl, "load_conversation_context", loader)
    monkeypatch.setattr(repl, "save_buffer", saver)
    inputs = iter(["Call git_status", "exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    provider = Mock()
    provider.fit_context.side_effect = lambda messages, *args, **kwargs: messages

    sandbox = Mock()
    registry = ToolRegistry()

    @registry.register(ToolType.GIT)
    def git_status() -> str:
        return "Unused local execution"

    calls = []

    def query(messages, schemas):
        calls.append(list(messages))
        if len(calls) == 1:
            return QueryResult(
                "",
                200,
                "OK",
                role=MessageRole.HARNESS,
                tool_calls=(ToolCall("git_status", {}),),
                finish_reason="stop",
            )
        return QueryResult(
            "",
            200,
            "OK",
            role=MessageRole.HARNESS,
            tool_calls=(
                ToolCall(
                    "final_answer",
                    {"answer": "No commits yet on main; init.txt is untracked."},
                ),
            ),
            finish_reason="stop",
        )

    provider.query.side_effect = query
    sandbox.query.return_value = QueryResult(
        "## No commits yet on main\n?? init.txt", 200, "OK"
    )
    loop = AgentLoop(provider, sandbox, registry)

    repl.run_repl(loop)

    assert len(calls) == 2
    for messages in calls:
        assert [m.content for m in messages if m.role == MessageRole.USER] == [
            "Call git_status"
        ]
        assert messages[0].content == loop.default_prompt
        assert any("Old assistant claim" in m.content for m in messages)
    assert calls[1][-1].role == MessageRole.SANDBOX
    assert calls[1][-1].tool_name == "git_status"
    assert calls[1][-1].content == "## No commits yet on main\n?? init.txt"
    loader.assert_called_once()
    saver.assert_called_once()
    saved = saver.call_args.args[2]
    assert [m.role for m in saved] == [MessageRole.USER, MessageRole.HARNESS]
    assert path.read_bytes() == original_file
