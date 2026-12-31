from unittest.mock import MagicMock

from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AIMessage

from nexora_langchain.config import BedrockConfig
from nexora_langchain.prompts import tool_prompt
from nexora_langchain.tools import MACHINE_TOOLS


def test_adapter_binds_tools_and_normalizes_bedrock_response() -> None:
    config = BedrockConfig()
    client = MagicMock()
    model = ChatBedrockConverse(
        model=config.model_id,
        region_name=config.region,
        client=client,
        bedrock_client=MagicMock(),
    )
    chain = tool_prompt | model.bind_tools(MACHINE_TOOLS)
    client.converse.assert_not_called()
    client.converse.return_value = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"text": "Checking the request."},
                    {
                        "toolUse": {
                            "name": "get_machine_status",
                            "toolUseId": "abc",
                            "input": {"machine_id": "ROB-001"},
                        }
                    },
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 30, "outputTokens": 8, "totalTokens": 38},
        "metrics": {"latencyMs": 200},
    }
    response = chain.invoke({"question": "What is the status of ROB-001?"})
    client.converse.assert_called_once()
    binding = client.converse.call_args.kwargs["toolConfig"]
    assert {t["toolSpec"]["name"] for t in binding["tools"]} == {t.name for t in MACHINE_TOOLS}
    assert "toolChoice" not in binding
    assert isinstance(response, AIMessage)
    assert response.text == "Checking the request."
    assert response.tool_calls == [
        {
            "name": "get_machine_status",
            "args": {"machine_id": "ROB-001"},
            "id": "abc",
            "type": "tool_call",
        }
    ]
    assert response.usage_metadata and response.usage_metadata["total_tokens"] == 38
