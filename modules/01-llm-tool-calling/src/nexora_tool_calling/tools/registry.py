from collections.abc import Callable
from typing import Any

from pydantic import ValidationError, validate_call

from nexora_tool_calling.domain.machine import MachineStatus
from nexora_tool_calling.tools.handlers import (
    get_machine_status,
    get_machines_by_status,
    list_machines,
)

_TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "get_machine_status": validate_call(get_machine_status),
    "list_machines": validate_call(list_machines),
    "get_machines_by_status": validate_call(get_machines_by_status),
}


def dispatch(name: str, arguments: object) -> dict[str, Any]:
    handler = _TOOLS.get(name)
    if handler is None:
        return {"error": {"code": "UNKNOWN_TOOL", "message": "Tool is not registered."}}
    if not isinstance(arguments, dict) or not all(isinstance(k, str) for k in arguments):
        return {"error": {"code": "INVALID_ARGUMENTS", "message": "Expected a JSON object."}}
    try:
        return handler(**arguments)
    except ValidationError:
        # Describe the contract without echoing untrusted values or exception text.
        messages = {
            "get_machine_status": "Provide only machine_id, a nonempty string.",
            "list_machines": "Provide an empty object. This tool takes no arguments.",
            "get_machines_by_status": "Provide only status, one of: " + ", ".join(MachineStatus),
        }
        return {"error": {"code": "INVALID_ARGUMENTS", "message": messages[name]}}
    except Exception:
        return {"error": {"code": "TOOL_EXECUTION_FAILED", "message": "Tool execution failed."}}
