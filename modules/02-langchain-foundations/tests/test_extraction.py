from unittest.mock import MagicMock

import pytest
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from nexora_langchain.config import BedrockConfig
from nexora_langchain.prompts import extraction_prompt
from nexora_langchain.schemas import MachineQuery


@pytest.mark.parametrize("machine_id", ["rob-001", "invalid"])
def test_bedrock_adapter_retains_raw_reply(machine_id: str) -> None:
    config = BedrockConfig()
    client = MagicMock()
    model = ChatBedrockConverse(
        model=config.model_id,
        region_name=config.region,
        max_tokens=config.max_tokens,
        client=client,
        bedrock_client=MagicMock(),
    )
    tool_use = {
        "toolUseId": "test-1",
        "name": "MachineQuery",
        "input": {"machine_id": machine_id, "measurement": "vibration"},
    }
    client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"toolUse": tool_use}]}},
        "stopReason": "tool_use",
        "usage": {"inputTokens": 24, "outputTokens": 10, "totalTokens": 34},
        "metrics": {"latencyMs": 150},
    }
    chain = extraction_prompt | model.with_structured_output(MachineQuery, include_raw=True)
    result = chain.invoke({"question": "What is the vibration of ROB-001?"})
    client.converse.assert_called_once()
    request = client.converse.call_args.kwargs
    assert request["toolConfig"]["toolChoice"] == {"tool": {"name": "MachineQuery"}}
    assert "outputConfig" not in request
    assert isinstance(result, dict)
    raw = result["raw"]
    assert isinstance(raw, AIMessage)
    assert raw.response_metadata["stopReason"] == "tool_use"
    assert raw.usage_metadata and raw.usage_metadata["total_tokens"] == 34
    assert raw.tool_calls[0]["args"]["machine_id"] == machine_id
    if machine_id == "invalid":
        assert result["parsed"] is None
        assert isinstance(result["parsing_error"], ValidationError)
    else:
        assert result["parsed"] == MachineQuery(machine_id="ROB-001", measurement="vibration")
        assert result["parsing_error"] is None
