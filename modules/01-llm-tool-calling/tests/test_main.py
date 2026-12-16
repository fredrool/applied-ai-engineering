import json
from unittest.mock import patch

import pytest

from nexora_tool_calling.config import load_config
from nexora_tool_calling.main import main


def test_main(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("BEDROCK_MODEL_ID", "test-model")
    monkeypatch.setenv("BEDROCK_MAX_TOKENS", "128")
    answer = "Predictive maintenance uses sensor data to anticipate failures."
    response = {
        "output": {"message": {"role": "assistant", "content": [{"text": answer}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 15, "outputTokens": 12, "totalTokens": 27},
    }
    with patch("nexora_tool_calling.bedrock_client.boto3.client") as create_client:
        client = create_client.return_value
        client.converse.return_value = response
        main()

    create_client.assert_called_once_with("bedrock-runtime", region_name="us-west-2")
    question = "What is predictive maintenance in a manufacturing environment?"
    client.converse.assert_called_once_with(
        modelId="test-model",
        messages=[{"role": "user", "content": [{"text": question}]}],
        inferenceConfig={"maxTokens": 128},
    )
    text, raw = capsys.readouterr().out.split("\n\nRaw Bedrock response\n")
    assert text == answer
    assert json.loads(raw) == response


def test_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AWS_REGION", "BEDROCK_MODEL_ID", "BEDROCK_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)

    config = load_config()
    assert config.region == "us-east-1"
    assert config.model_id == "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert config.max_tokens == 512
