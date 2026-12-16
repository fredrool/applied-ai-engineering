from unittest.mock import patch

from nexora_tool_calling.bedrock_client import BedrockClient
from nexora_tool_calling.config import BedrockConfig
from nexora_tool_calling.domain.machine import MachineStatus
from nexora_tool_calling.tools.definitions import TOOL_CONFIG


def test_tool_definitions() -> None:
    expected = {
        "get_machine_status": {"machine_id": {"type": "string"}},
        "list_machines": {},
        "get_machines_by_status": {
            "status": {"type": "string", "enum": [status.value for status in MachineStatus]},
        },
    }
    assert TOOL_CONFIG["toolChoice"] == {"auto": {}}
    specs = [tool["toolSpec"] for tool in TOOL_CONFIG["tools"]]
    assert len(specs) == len(expected)
    assert {spec["name"] for spec in specs} == set(expected)
    for spec in specs:
        properties = expected[spec["name"]]
        assert spec["description"].strip()
        assert spec["inputSchema"]["json"] == {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }


def test_client_omits_tool_config_by_default() -> None:
    with patch("nexora_tool_calling.bedrock_client.boto3.client") as create_client:
        client = BedrockClient(BedrockConfig())
        response = client.converse([{"role": "user", "content": [{"text": "Hi"}]}], "Be concise.")

    converse = create_client.return_value.converse
    assert "toolConfig" not in converse.call_args.kwargs
    assert response is converse.return_value
