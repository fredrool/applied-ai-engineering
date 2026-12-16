from collections.abc import Callable
from typing import Any

from pydantic import ValidationError, validate_call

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
        return {"error": {"code": "unknown_tool", "message": "Tool is not registered."}}
    if not isinstance(arguments, dict):
        return {"error": {"code": "invalid_arguments", "message": "Expected a JSON object."}}
    try:
        return handler(**arguments)
    except ValidationError as exc:
        details = [
            {"path": list(error["loc"]), "message": error["msg"]}
            for error in exc.errors(include_input=False)
        ]
        return {"error": {"code": "invalid_arguments", "details": details}}
