import json
from unittest.mock import patch

import pytest

from nexora_tool_calling.config import load_config
from nexora_tool_calling.main import main
from nexora_tool_calling.prompts import SYSTEM_PROMPT
from nexora_tool_calling.tools.definitions import TOOL_CONFIG


def test_multi_turn_session(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("BEDROCK_MODEL_ID", "test-model")
    monkeypatch.setenv("BEDROCK_MAX_TOKENS", "128")
    assistant = {
        "role": "assistant",
        "content": [
            {"text": "No live data."},
            {"reasoningContent": {"redactedContent": b"opaque"}},
            {"text": "Check the dashboard."},
        ],
    }
    response = {
        "stopReason": "end_turn",
        "output": {"message": assistant},
        "usage": {"inputTokens": 15, "outputTokens": 12},
        "metrics": {"latencyMs": 320},
    }
    inputs = ["  ", "Status?", "Which dashboard?", "/reset", "What is downtime?", "/exit"]
    with (
        patch("nexora_tool_calling.bedrock_client.boto3.client") as create_client,
        patch("builtins.input", side_effect=inputs),
    ):
        client = create_client.return_value
        client.converse.return_value = response
        main()

    create_client.assert_called_once_with("bedrock-runtime", region_name="us-west-2")
    calls = client.converse.call_args_list
    assert len(calls) == 3
    first = {"role": "user", "content": [{"text": "Status?"}]}
    follow_up = {"role": "user", "content": [{"text": "Which dashboard?"}]}
    fresh = {"role": "user", "content": [{"text": "What is downtime?"}]}
    assert [call.kwargs["messages"] for call in calls] == [
        [first],
        [first, assistant, follow_up],
        [fresh],
    ]
    for call in calls:
        assert call.kwargs["system"] == [{"text": SYSTEM_PROMPT}]
        assert call.kwargs["toolConfig"] == TOOL_CONFIG
        assert call.kwargs["modelId"] == "test-model"
        assert call.kwargs["inferenceConfig"] == {"maxTokens": 128}

    output = capsys.readouterr().out
    assert output.count("No live data.\nCheck the dashboard.") == 3
    assert "opaque" not in output
    assert output.count("Input tokens: 15 | Output tokens: 12 | Latency: 320 ms") == 3


@pytest.mark.parametrize("request_count", [1, 2])
def test_tool_requests_preserve_completed_turns(
    request_count: int, capsys: pytest.CaptureFixture[str]
) -> None:
    requests = [
        {"name": "get_machine_status", "toolUseId": "req-1", "input": {"machine_id": "CNC-001"}},
        {"name": "list_machines", "toolUseId": "req-2", "input": {}},
    ][:request_count]
    answer = {"role": "assistant", "content": [{"text": "Downtime is time out of service."}]}
    normal = {
        "stopReason": "end_turn",
        "output": {"message": answer},
        "usage": {"inputTokens": 10, "outputTokens": 8},
        "metrics": {"latencyMs": 100},
    }
    tool_message = {
        "role": "assistant",
        "content": [{"text": "Checking."}, *({"toolUse": request} for request in requests)],
    }
    tool_response = {
        "stopReason": "tool_use",
        "output": {"message": tool_message},
        "usage": {"inputTokens": 42, "outputTokens": 20},
        "metrics": {"latencyMs": 350},
    }
    inputs = ["What is downtime?", "Check CNC-001.", "Give an example.", "/exit"]
    with (
        patch("nexora_tool_calling.bedrock_client.boto3.client") as create_client,
        patch("builtins.input", side_effect=inputs),
    ):
        converse = create_client.return_value.converse
        converse.side_effect = [normal, tool_response, normal]
        main()

    assert converse.call_count == 3
    assert converse.call_args.kwargs["messages"] == [
        {"role": "user", "content": [{"text": "What is downtime?"}]},
        answer,
        {"role": "user", "content": [{"text": "Give an example."}]},
    ]
    output = capsys.readouterr().out
    assert output.count("Tool request (not executed)") == request_count
    for request in requests:
        assert json.dumps(request, indent=2) in output
    assert "Input tokens: 42 | Output tokens: 20 | Latency: 350 ms" in output


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, EOFError])
def test_graceful_exit(interrupt: type[BaseException], capsys: pytest.CaptureFixture[str]) -> None:
    with (
        patch("nexora_tool_calling.bedrock_client.boto3.client") as create_client,
        patch("builtins.input", side_effect=interrupt),
    ):
        main()

    create_client.return_value.converse.assert_not_called()
    assert "Goodbye." in capsys.readouterr().out


def test_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AWS_REGION", "BEDROCK_MODEL_ID", "BEDROCK_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)

    config = load_config()
    assert config.region == "us-east-1"
    assert config.model_id == "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert config.max_tokens == 512
