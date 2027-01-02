import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult

from nexora_langchain.agent import run_agent
from nexora_langchain.main import main
from nexora_langchain.prompts import AGENT_SYSTEM_PROMPT, SYSTEM_PROMPT
from nexora_langchain.tools import MACHINE_TOOLS


class ScriptedModel(BaseChatModel):
    script: MagicMock

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self

    def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.script(messages))])


def lookup(machine: str, call_id: str) -> ToolCall:
    return ToolCall(
        name="get_machine_status", args={"machine_id": machine}, id=call_id, type="tool_call"
    )


def reply(text: str, *calls: ToolCall) -> AIMessage:
    return AIMessage(
        content=text,
        tool_calls=list(calls),
        usage_metadata={"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
    )


def test_individual_lookups_and_follow_up(capsys: pytest.CaptureFixture[str]) -> None:
    script = MagicMock(
        side_effect=[
            reply("", lookup("PKG-001", "pkg"), lookup("CNC-002", "cnc")),
            reply("Simulated: PKG-001 IDLE, CNC-002 MAINTENANCE."),
            reply("The latter was in maintenance."),
        ]
    )
    agent = create_agent(
        ScriptedModel(script=script), MACHINE_TOOLS, system_prompt=AGENT_SYSTEM_PROMPT
    )
    history: list[BaseMessage] = []
    with patch("nexora_langchain.agent.perf_counter", side_effect=[1, 1.25]):
        run_agent(agent, history, "Look up PKG-001 and CNC-002 individually.")
    assert [type(m) for m in history] == [
        HumanMessage,
        AIMessage,
        ToolMessage,
        ToolMessage,
        AIMessage,
    ]
    results = {
        m.tool_call_id: json.loads(m.text)["machine"] for m in history if isinstance(m, ToolMessage)
    }
    assert results["pkg"]["machine_id"] == "PKG-001"
    assert results["pkg"]["status"] == "IDLE"
    assert results["cnc"]["machine_id"] == "CNC-002"
    assert results["cnc"]["status"] == "MAINTENANCE"
    assert script.call_args.args[0][1:] == history[:-1]
    output = capsys.readouterr().out
    assert "Model invocations: 2 | Tool requests: 2 | Tool results: 2" in output
    assert 'Request [pkg] get_machine_status {"machine_id": "PKG-001"}' in output
    assert "Result [pkg]" in output and "Result [cnc]" in output
    assert "Nexora: Simulated: PKG-001 IDLE, CNC-002 MAINTENANCE." in output
    assert "Input tokens: 20\nOutput tokens: 6\nTotal tokens: 26" in output
    assert "Client-side execution duration: 0.250 s" in output
    assert "Agent history: 0 before, 5 after" in output

    run_agent(agent, history, "What about the latter?")
    assert len(history) == 7
    assert script.call_args.args[0][1:] == history[:-1]
    for call in script.call_args_list:
        messages = call.args[0]
        assert messages[0].content == AGENT_SYSTEM_PROMPT
        assert sum(isinstance(m, SystemMessage) for m in messages) == 1
    output = capsys.readouterr().out
    assert "Result [pkg]" not in output
    assert "Model invocations: 1 | Tool requests: 0 | Tool results: 0" in output
    assert "Input tokens: 10\nOutput tokens: 3\nTotal tokens: 13" in output
    assert "Agent history: 5 before, 7 after" in output


def test_successive_rounds_and_missing_usage(capsys: pytest.CaptureFixture[str]) -> None:
    script = MagicMock(
        side_effect=[
            reply("", lookup("CNC-003", "known")),
            reply("", lookup("CNC-999", "missing")),
            AIMessage(
                content=[
                    {"type": "reasoning", "reasoning": "hidden block"},
                    {"type": "text", "text": "Simulated fault. CNC-999 was not found."},
                ],
                response_metadata={"private": "hidden metadata"},
            ),
        ]
    )
    agent = create_agent(
        ScriptedModel(script=script), MACHINE_TOOLS, system_prompt=AGENT_SYSTEM_PROMPT
    )
    history: list[BaseMessage] = []
    run_agent(agent, history, "Compare CNC-003 with CNC-999")
    assert [type(m) for m in history] == [
        HumanMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
    ]
    assert json.loads(history[2].text)["machine"]["status"] == "FAULT"
    assert json.loads(history[4].text) == {
        "simulated": True,
        "machine_id": "CNC-999",
        "found": False,
    }
    assert history[-1].response_metadata["private"] == "hidden metadata"
    output = capsys.readouterr().out
    assert "hidden" not in output
    assert "Nexora: Simulated fault. CNC-999 was not found." in output
    assert "Model invocations: 3 | Tool requests: 2 | Tool results: 2" in output
    assert "Usage metadata missing for 1 of 3" in output
    assert "Total tokens: unavailable" in output


def test_cli_isolation_failure_and_reset(capsys: pytest.CaptureFixture[str]) -> None:
    script = MagicMock(
        side_effect=[
            reply("Chat only."),
            reply("", lookup("ROB-001", "one")),
            reply("Simulated ROB-001 is running."),
            reply("", lookup("CNC-002", "discard")),
            RuntimeError("hidden error details"),
            reply("ROB-001."),
            reply("Still chat only."),
            reply("Which machine?"),
            reply("New conversation."),
        ]
    )
    inputs = [
        "/agent   ",
        "Hello",
        "/agent Check ROB-001",
        "/agent Check CNC-002",
        "/agent Which one?",
        "Follow up",
        "/reset",
        "/agent Which one?",
        "Hello",
        "/exit",
    ]
    with (
        patch("nexora_langchain.main.create_model", return_value=ScriptedModel(script=script)),
        patch("nexora_langchain.main.create_agent", wraps=create_agent) as build,
        patch("builtins.input", side_effect=inputs),
    ):
        main()
    build.assert_called_once()
    calls = [call.args[0] for call in script.call_args_list]
    assert len(calls) == 9
    assert [m.content for m in calls[1]] == [AGENT_SYSTEM_PROMPT, "Check ROB-001"]
    assert calls[5][:-1] == calls[3][:-1]
    assert calls[5][-1].content == "Which one?"
    assert [m.content for m in calls[6]] == [SYSTEM_PROMPT, "Hello", "Chat only.", "Follow up"]
    assert [m.content for m in calls[7]] == [AGENT_SYSTEM_PROMPT, "Which one?"]
    assert [m.content for m in calls[8]] == [SYSTEM_PROMPT, "Hello"]
    output = capsys.readouterr().out
    assert "Usage: /agent <question>" in output
    assert "Agent request failed (RuntimeError). History unchanged." in output
    assert "hidden" not in output and "discard" not in output
    assert "Model invocations: 2 | Tool requests: 1 | Tool results: 1" in output
    assert "Agent history: 4 before, 6 after" in output


def test_incomplete_answer_preserves_previous_turn(capsys: pytest.CaptureFixture[str]) -> None:
    script = MagicMock(
        side_effect=[
            reply("First answer."),
            AIMessage(content=[{"type": "reasoning", "reasoning": "private block"}]),
            reply("Recovered."),
        ]
    )
    agent = create_agent(
        ScriptedModel(script=script), MACHINE_TOOLS, system_prompt=AGENT_SYSTEM_PROMPT
    )
    history: list[BaseMessage] = []
    run_agent(agent, history, "First question")
    saved = history.copy()
    run_agent(agent, history, "Incomplete")
    assert history == saved
    run_agent(agent, history, "Retry")
    assert script.call_args.args[0][1:-1] == saved
    output = capsys.readouterr().out
    assert "no complete answer" in output
    assert "private block" not in output
    assert "Nexora: Recovered." in output


def test_graph_step_limit_rolls_back(capsys: pytest.CaptureFixture[str]) -> None:
    script = MagicMock(side_effect=[reply("", lookup("ROB-001", str(i))) for i in range(8)])
    agent = create_agent(
        ScriptedModel(script=script), MACHINE_TOOLS, system_prompt=AGENT_SYSTEM_PROMPT
    )
    history: list[BaseMessage] = []
    with patch("nexora_langchain.agent.RECURSION_LIMIT", 4):
        run_agent(agent, history, "Loop")
    assert history == []
    assert "graph step limit" in capsys.readouterr().out
