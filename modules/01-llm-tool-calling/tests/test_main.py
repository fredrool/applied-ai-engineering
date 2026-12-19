import json
from unittest.mock import patch

import pytest
from botocore.exceptions import ClientError, NoCredentialsError, ReadTimeoutError

from nexora_tool_calling.config import load_config
from nexora_tool_calling.main import main
from nexora_tool_calling.prompts import SYSTEM_PROMPT
from nexora_tool_calling.tools.definitions import TOOL_CONFIG


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AWS_REGION", "BEDROCK_MODEL_ID", "BEDROCK_MAX_TOKENS", "NEXORA_LOG_LEVEL"):
        monkeypatch.delenv(name, raising=False)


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

    sdk_config = create_client.call_args.kwargs["config"]
    create_client.assert_called_once_with(
        "bedrock-runtime", region_name="us-west-2", config=sdk_config
    )
    assert sdk_config.retries == {"mode": "standard", "total_max_attempts": 3}
    assert sdk_config.connect_timeout == 5
    assert sdk_config.read_timeout == 60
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
def test_cli_displays_tool_execution_and_totals(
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
    inputs = ["What is downtime?", "Check CNC-001.", "/exit"]
    with (
        patch("nexora_tool_calling.bedrock_client.boto3.client") as create_client,
        patch("builtins.input", side_effect=inputs),
    ):
        converse = create_client.return_value.converse
        converse.side_effect = [normal, tool_response, normal]
        main()

    assert converse.call_count == 3
    output = capsys.readouterr().out
    assert output.count("Tool request") == output.count("Tool result") == request_count
    assert '"status": "RUNNING"' in output
    assert output.count("Downtime is time out of service.") == 2
    for request in requests:
        assert json.dumps(request, indent=2) in output
    assert "Input tokens: 52 | Output tokens: 28 | Latency: 450 ms | Invocations: 2" in output


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, EOFError])
def test_graceful_exit(interrupt: type[BaseException], capsys: pytest.CaptureFixture[str]) -> None:
    with (
        patch("nexora_tool_calling.bedrock_client.boto3.client") as create_client,
        patch("builtins.input", side_effect=interrupt),
    ):
        main()

    create_client.return_value.converse.assert_not_called()
    assert "Goodbye." in capsys.readouterr().out


@pytest.mark.parametrize(
    "failure, expected",
    [
        (
            ClientError(
                {
                    "Error": {"Code": "ThrottlingException", "Message": "private detail"},
                    "ResponseMetadata": {"RetryAttempts": 2, "HTTPStatusCode": 429},
                },
                "Converse",
            ),
            "throttled",
        ),
        (
            ClientError(
                {"Error": {"Code": "AccessDeniedException", "Message": "private detail"}},
                "Converse",
            ),
            "access denied",
        ),
        (
            ClientError({"Error": {"Code": "ExpiredToken"}}, "Converse"),
            "expired",
        ),
        (
            ClientError({"ResponseMetadata": {"HTTPStatusCode": 503}}, "Converse"),
            "temporarily unavailable",
        ),
        (NoCredentialsError(), "credentials"),
        (ReadTimeoutError(endpoint_url="private detail"), "connection"),
        (
            {
                "stopReason": "private detail",
                "usage": {"inputTokens": 1, "outputTokens": 1},
                "metrics": {"latencyMs": 10},
            },
            "Unexpected Bedrock stop reason",
        ),
        ({"stopReason": "end_turn"}, "Missing Bedrock usage"),
    ],
)
def test_cli_recovers_without_retrying(
    failure: object, expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    normal = {
        "stopReason": "end_turn",
        "output": {"message": {"role": "assistant", "content": [{"text": "Complete."}]}},
        "usage": {"inputTokens": 8, "outputTokens": 2},
        "metrics": {"latencyMs": 40},
    }
    with (
        patch("nexora_tool_calling.bedrock_client.boto3.client") as create_client,
        patch("builtins.input", side_effect=["First", "Failed", "Next", "/exit"]),
    ):
        converse = create_client.return_value.converse
        converse.side_effect = [normal, failure, normal]
        main()
    assert converse.call_count == 3
    assert converse.call_args.kwargs["messages"] == [
        {"role": "user", "content": [{"text": "First"}]},
        normal["output"]["message"],
        {"role": "user", "content": [{"text": "Next"}]},
    ]
    output = capsys.readouterr().out
    assert output.count("Complete.") == 2
    assert "Turn failed" in output and expected in output
    assert "private detail" not in output


def test_credentials_failure_at_startup(capsys: pytest.CaptureFixture[str]) -> None:
    with patch("nexora_tool_calling.bedrock_client.boto3.client", side_effect=NoCredentialsError()):
        main()
    assert "Startup failed: Check your AWS profile and credentials" in capsys.readouterr().out


@pytest.mark.parametrize(
    "name, value",
    [
        ("AWS_REGION", " "),
        ("BEDROCK_MODEL_ID", ""),
        ("BEDROCK_MAX_TOKENS", "0"),
        ("BEDROCK_MAX_TOKENS", "private-value"),
    ],
)
def test_invalid_configuration_stops_before_client_creation(
    name: str, value: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(name, value)
    with patch("nexora_tool_calling.bedrock_client.boto3.client") as create_client:
        main()
    create_client.assert_not_called()
    stdout, stderr = capsys.readouterr()
    assert "Startup failed" in stdout and name in stdout
    assert "private-value" not in stdout + stderr
    assert not stderr


def test_config_defaults() -> None:
    config = load_config()
    assert config.region == "us-east-1"
    assert config.model_id == "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert config.max_tokens == 512


@pytest.mark.parametrize("level, count", [("INFO", 8), ("ERROR", 2)])
def test_cli_log_streams(
    level: str, count: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("NEXORA_LOG_LEVEL", level)
    normal = {
        "stopReason": "end_turn",
        "output": {"message": {"role": "assistant", "content": [{"text": "Private answer"}]}},
        "usage": {"inputTokens": 8, "outputTokens": 2},
        "metrics": {"latencyMs": 40},
    }
    with (
        patch("nexora_tool_calling.bedrock_client.boto3.client") as create_client,
        patch("builtins.input", side_effect=["Private question", "Retry", "/exit"]),
    ):
        create_client.return_value.converse.side_effect = [NoCredentialsError(), normal]
        main()

    stdout, stderr = capsys.readouterr()
    assert stdout.count("SDK retries: n/a") == 2
    assert "Input tokens: n/a" in stdout
    assert "Private answer" in stdout
    assert "agent_turn" not in stdout
    assert "Private" not in stderr
    events = [json.loads(line) for line in stderr.splitlines()]
    assert len(events) == count
    assert all(event["turn_id"] in stdout for event in events)
