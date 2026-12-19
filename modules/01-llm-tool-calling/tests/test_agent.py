import json
import logging
from datetime import datetime
from typing import Any
from unittest.mock import Mock, patch

import pytest
from botocore.exceptions import ClientError

from nexora_tool_calling.agent import Agent, TurnError
from nexora_tool_calling.bedrock_client import BedrockClient
from nexora_tool_calling.prompts import SYSTEM_PROMPT
from nexora_tool_calling.tools.definitions import TOOL_CONFIG


def request(identifier: str, name: str = "list_machines", **args: str) -> dict[str, Any]:
    return {"toolUse": {"toolUseId": identifier, "name": name, "input": args}}


def response(*requests: dict[str, Any]) -> dict[str, Any]:
    return {
        "stopReason": "tool_use" if requests else "end_turn",
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": "Checking." if requests else "Done."}, *requests],
            }
        },
        "usage": {"inputTokens": 13, "outputTokens": 7},
        "metrics": {"latencyMs": 50},
    }


def test_direct_answer() -> None:
    client = Mock(spec=BedrockClient)
    client.converse.return_value = response()
    agent = Agent(client)
    answer = agent.run_turn("Hi")
    user = {"role": "user", "content": [{"text": "Hi"}]}
    client.converse.assert_called_once_with([user], SYSTEM_PROMPT, TOOL_CONFIG)
    assert agent.conversation.messages == [user, response()["output"]["message"]]
    assert answer == response()["output"]["message"]
    m = agent.metrics
    assert (m.invocations, m.input_tokens, m.output_tokens, m.latency_ms) == (1, 13, 7, 50)


def test_single_tool_and_complete_history() -> None:
    client = Mock(spec=BedrockClient)
    first = response(request("a", "get_machine_status", machine_id="CNC-003"))
    first["output"]["message"]["content"].insert(0, {"reasoningContent": {"redactedContent": b"x"}})
    client.converse.side_effect = [first, response(), response()]
    agent = Agent(client)
    answer = agent.run_turn("Check CNC-003")
    messages = client.converse.call_args.args[0]
    assert messages[1] == first["output"]["message"]
    assert messages[2]["role"] == "user"
    result = messages[2]["content"][0]["toolResult"]
    assert result["toolUseId"] == "a"
    assert result["status"] == "success"
    assert result["content"][0]["json"]["status"] == "FAULT"
    assert agent.conversation.messages == [*messages, answer]
    agent.run_turn("Explain")
    assert client.converse.call_args.args[0][:-1] == [*messages, answer]
    m = agent.metrics
    assert (m.invocations, m.input_tokens, m.output_tokens, m.latency_ms) == (1, 13, 7, 50)


def test_grouped_results_and_multiple_rounds() -> None:
    client = Mock(spec=BedrockClient)
    client.converse.side_effect = [
        response(request("a"), request("b", "get_machines_by_status", status="IDLE")),
        response(request("c", "get_machine_status", machine_id="PKG-001")),
        response(),
    ]
    agent = Agent(client)
    agent.run_turn("Compare")
    messages = agent.conversation.messages
    assert [m["role"] for m in messages] == ["user", "assistant"] * 3
    assert [b["toolResult"]["toolUseId"] for b in messages[2]["content"]] == ["a", "b"]
    assert messages[4]["content"][0]["toolResult"]["toolUseId"] == "c"
    m = agent.metrics
    assert (m.invocations, m.input_tokens, m.output_tokens, m.latency_ms) == (3, 39, 21, 150)
    for index, call in enumerate(client.converse.call_args_list):
        assert call.args == (messages[: 2 * index + 1], SYSTEM_PROMPT, TOOL_CONFIG)


def test_mixed_errors_and_success_are_returned_to_model() -> None:
    client = Mock(spec=BedrockClient)
    client.converse.side_effect = [
        response(
            request("a", "get_machine_status", machine_id="X"),
            request("b", "delete_machine"),
            request("c", "get_machines_by_status", status="INVALID"),
            request("d"),
        ),
        response(),
    ]
    Agent(client).run_turn("Check")
    results = [b["toolResult"] for b in client.converse.call_args.args[0][-1]["content"]]
    assert [r["toolUseId"] for r in results] == ["a", "b", "c", "d"]
    assert [r["status"] for r in results] == ["error", "error", "error", "success"]
    assert [r["content"][0]["json"]["error"]["code"] for r in results[:3]] == [
        "MACHINE_NOT_FOUND",
        "UNKNOWN_TOOL",
        "INVALID_ARGUMENTS",
    ]


def test_model_corrects_invalid_status() -> None:
    client = Mock(spec=BedrockClient)
    client.converse.side_effect = [
        response(request("bad", "get_machines_by_status", status="BROKEN")),
        response(request("fixed", "get_machines_by_status", status="FAULT")),
        response(),
    ]
    agent = Agent(client)
    agent.run_turn("Which machines have a fault?")
    first = client.converse.call_args_list[1].args[0][-1]["content"][0]["toolResult"]
    assert first["toolUseId"] == "bad"
    assert first["status"] == "error"
    error = first["content"][0]["json"]["error"]
    assert error["code"] == "INVALID_ARGUMENTS"
    assert all(s in error["message"] for s in ("RUNNING", "IDLE", "MAINTENANCE", "FAULT"))
    second = client.converse.call_args.args[0][-1]["content"][0]["toolResult"]
    assert second["toolUseId"] == "fixed"
    assert second["status"] == "success"
    assert second["content"][0]["json"]["machines"][0]["machine_id"] == "CNC-003"


def test_execution_exception_is_sanitized_and_other_tools_continue() -> None:
    client = Mock(spec=BedrockClient)
    client.converse.side_effect = [
        response(request("a", "get_machine_status", machine_id="X"), request("b")),
        response(),
    ]
    with patch(
        "nexora_tool_calling.tools.handlers._repository.get_by_id",
        side_effect=RuntimeError("private backend detail"),
    ):
        Agent(client).run_turn("Check")
    messages = client.converse.call_args.args[0]
    assert "private backend detail" not in str(messages)
    first, second = [b["toolResult"] for b in messages[-1]["content"]]
    assert first["toolUseId"] == "a"
    assert first["status"] == "error"
    error = first["content"][0]["json"]["error"]
    assert error["code"] == "TOOL_EXECUTION_FAILED"
    assert error["message"]
    assert second["toolUseId"] == "b"
    assert second["status"] == "success"


@pytest.mark.parametrize(
    "malformed",
    [
        None,
        {},
        response() | {"usage": None},
        response() | {"output": {}},
        response() | {"stopReason": "content_filtered"},
        response() | {"stopReason": "tool_use"},
        response(request("a")) | {"stopReason": "end_turn"},
        response(request("a"), {"toolResult": {"toolUseId": "a", "content": [{"text": "x"}]}}),
        response(request("a"), {"SDK_UNKNOWN_MEMBER": {"name": "futureBlock"}}),
        response(request("a"), request("b", "invalid name")),
        response(request("a"), {"text": "Mixed", **request("b")}),
        response({"toolUse": None}),
        response({"toolUse": {"name": "list_machines", "input": {}}}),
        response(request("a"), request("a")),
        response(request("a"), request("")),
        response() | {"output": {"message": {"role": "assistant", "content": []}}},
        response() | {"output": {"message": {"role": "assistant", "content": [{"text": " "}]}}},
    ],
)
def test_malformed_response_is_never_committed(malformed: object) -> None:
    client = Mock(spec=BedrockClient)
    client.converse.return_value = malformed
    agent = Agent(client)
    with patch("nexora_tool_calling.agent.dispatch") as dispatch, pytest.raises(TurnError):
        agent.run_turn("Check")
    dispatch.assert_not_called()
    assert agent.conversation.messages == []


@pytest.mark.parametrize("finish", [True, False])
def test_tenth_invocation_boundary(finish: bool) -> None:
    client = Mock(spec=BedrockClient)
    rounds = [response(request(str(i))) for i in range(10)]
    if finish:
        rounds[-1] = response()
    client.converse.side_effect = rounds
    agent = Agent(client)
    if finish:
        agent.run_turn("Long task")
        assert len(agent.conversation.messages) == 20
    else:
        with pytest.raises(TurnError, match="10"):
            agent.run_turn("Long task")
        assert agent.conversation.messages == []
    assert client.converse.call_count == 10
    m = agent.metrics
    assert (m.invocations, m.input_tokens, m.output_tokens, m.latency_ms) == (10, 130, 70, 500)


@pytest.mark.parametrize(
    "failure, expected",
    [
        (response() | {"stopReason": "max_tokens"}, TurnError),
        (response() | {"stopReason": "tool_use"}, TurnError),
        (TimeoutError("interrupted"), TimeoutError),
    ],
)
def test_failure_preserves_previous_turn(failure: object, expected: type[Exception]) -> None:
    client = Mock(spec=BedrockClient)
    client.converse.side_effect = [response(), response(request("a")), failure, response()]
    agent = Agent(client)
    agent.run_turn("Hi")
    previous = agent.conversation.messages
    with pytest.raises(expected):
        agent.run_turn("Check")
    assert agent.conversation.messages == previous
    agent.run_turn("Try again")
    assert client.converse.call_args.args[0][:-1] == previous


@pytest.mark.parametrize("invalid", [True, -1, 1.5, "10"])
def test_invalid_usage_preserves_valid_measurements(invalid: object) -> None:
    client = Mock(spec=BedrockClient)
    malformed = response(request("a"))
    malformed["usage"]["inputTokens"] = invalid
    client.converse.return_value = malformed
    agent = Agent(client)
    with pytest.raises(TurnError, match="Invalid Bedrock usage"):
        agent.run_turn("Check")
    assert agent.conversation.messages == []
    assert agent.metrics.input_tokens is None
    assert agent.metrics.output_tokens == 7
    assert agent.metrics.latency_ms == 50
    assert agent.metrics.tool_requests == 0


def test_correlated_recovery_and_timing(caplog: pytest.LogCaptureFixture) -> None:
    client = Mock(spec=BedrockClient)
    first = response(
        request("a", "get_machine_status", machine_id="private-input"),
        request("b", "get_machine_status", machine_id="CNC-003"),
    )
    first["usage"].update(cacheReadInputTokens=8, cacheWriteInputTokens=0)
    first["ResponseMetadata"] = {"RetryAttempts": 2, "private": "private-metadata"}
    last = response()
    last["usage"]["cacheReadInputTokens"] = 4
    last["ResponseMetadata"] = {"RetryAttempts": 0}
    client.converse.side_effect = [first, last, response()]
    agent = Agent(client)
    caplog.set_level(logging.INFO, logger="nexora_tool_calling.observability")
    ticks = [0, 1, 3, 4, 5, 6, 9, 10, 14, 16]
    with patch("nexora_tool_calling.observability.perf_counter", side_effect=ticks):
        agent.run_turn("private-question")

    metrics = agent.metrics
    events = [json.loads(message) for message in caplog.messages]
    assert [event["event"] for event in events] == [
        "agent_turn_started",
        "llm_invocation_started",
        "llm_invocation_completed",
        "tool_execution_started",
        "tool_execution_failed",
        "tool_execution_started",
        "tool_execution_completed",
        "llm_invocation_started",
        "llm_invocation_completed",
        "agent_turn_completed",
    ]
    assert {event["turn_id"] for event in events} == {metrics.turn_id}
    assert all(datetime.fromisoformat(event["timestamp"]).tzinfo for event in events)
    for start, end in [(0, 9), (1, 2), (3, 4), (5, 6), (7, 8)]:
        assert events[start]["operation_id"] == events[end]["operation_id"]
    assert len({event["operation_id"] for event in events}) == 5
    assert events[4]["parent_id"] == events[6]["parent_id"] == events[2]["operation_id"]
    assert events[4]["name"] == "get_machine_status"
    assert events[4]["tool_use_id"] == "a"
    assert events[4]["error_code"] == "MACHINE_NOT_FOUND"
    assert events[4]["duration_ms"] == 1000
    assert events[6]["tool_use_id"] == "b"
    assert events[6]["duration_ms"] == 3000
    assert events[9]["status"] == "success"
    assert events[9]["duration_ms"] == metrics.duration_ms == 16000
    assert metrics.client_ms == 6000
    assert (metrics.tool_requests, metrics.tool_errors, metrics.tool_ms) == (2, 1, 4000)
    assert (metrics.input_tokens, metrics.output_tokens, metrics.latency_ms) == (26, 14, 100)
    assert (metrics.cache_read_tokens, metrics.cache_write_tokens) == (12, 0)
    assert metrics.reported["cache_write_tokens"] == 1
    assert metrics.invocations == 2
    assert metrics.sdk_retries == 2
    assert metrics.stop_reasons == ["tool_use", "end_turn"]
    for secret in ("private-", "CNC-003", "vibration_mm_s", "Done.", SYSTEM_PROMPT[:25]):
        assert secret not in caplog.text

    agent.run_turn("Again")
    assert agent.metrics.turn_id != metrics.turn_id
    assert agent.metrics.tool_requests == 0
    assert agent.metrics.sdk_retries is None
    assert agent.metrics.cache_read_tokens is agent.metrics.cache_write_tokens is None


def test_partial_metrics_survive_sdk_error(caplog: pytest.LogCaptureFixture) -> None:
    failure = ClientError(
        {
            "Error": {"Code": "ThrottlingException", "Message": "private-credential"},
            "ResponseMetadata": {"RetryAttempts": 2},
        },
        "Converse",
    )
    client = Mock(spec=BedrockClient)
    client.converse.side_effect = [response(request("a")), failure]
    agent = Agent(client)
    caplog.set_level(logging.INFO, logger="nexora_tool_calling.observability")
    with (
        patch("nexora_tool_calling.observability.perf_counter", side_effect=range(8)),
        pytest.raises(ClientError),
    ):
        agent.run_turn("Check")

    assert not agent.conversation.messages
    assert "private-credential" not in caplog.text
    call, turn = [json.loads(message) for message in caplog.messages[-2:]]
    assert call["event"] == "llm_invocation_failed"
    assert call["duration_ms"] == 1000
    assert call["input_tokens"] is call["latency_ms"] is None
    assert turn["event"] == "agent_turn_failed"
    assert turn["turn_id"] == call["turn_id"] == agent.metrics.turn_id
    assert turn["error_code"] == call["error_code"] == "ThrottlingException"
    assert turn["duration_ms"] == 7000
    assert turn["client_ms"] == 2000
    assert turn["tool_ms"] == 1000
    assert turn["invocations"] == 2
    assert turn["sdk_retries"] == 2
    assert turn["reported"]["sdk_retries"] == 1
    assert turn["input_tokens"] == agent.metrics.input_tokens == 13
    assert turn["stop_reasons"] == ["tool_use", None]
