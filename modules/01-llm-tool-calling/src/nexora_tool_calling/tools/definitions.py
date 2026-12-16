from typing import Any

from nexora_tool_calling.domain.machine import MachineStatus


def _tool(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    """Build a Bedrock tool spec with all declared inputs required."""
    return {
        "toolSpec": {
            "name": name,
            "description": description,
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
            },
        },
    }


TOOL_CONFIG: dict[str, Any] = {
    "tools": [
        _tool(
            "get_machine_status",
            "Retrieve the operational status and sensor readings of a specific machine.",
            {"machine_id": {"type": "string"}},
        ),
        _tool(
            "list_machines",
            "Retrieve the operational status and sensor readings of all machines.",
            {},
        ),
        _tool(
            "get_machines_by_status",
            "Retrieve all machines matching a specific operational status.",
            {"status": {"type": "string", "enum": [status.value for status in MachineStatus]}},
        ),
    ],
    "toolChoice": {"auto": {}},
}
