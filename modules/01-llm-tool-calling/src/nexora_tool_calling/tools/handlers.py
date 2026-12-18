from typing import Annotated, Any

from pydantic import StringConstraints

from nexora_tool_calling.domain.machine import MachineStatus
from nexora_tool_calling.repositories.machine_repository import MachineRepository

_repository = MachineRepository()


def get_machine_status(
    machine_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)],
) -> dict[str, Any]:
    machine = _repository.get_by_id(machine_id)
    if machine is None:
        return {"error": {"code": "MACHINE_NOT_FOUND", "message": "Machine ID not found."}}
    return machine.model_dump(mode="json")


def list_machines() -> dict[str, Any]:
    return {"machines": [m.model_dump(mode="json") for m in _repository.list_all()]}


def get_machines_by_status(status: MachineStatus) -> dict[str, Any]:
    return {
        "machines": [
            m.model_dump(mode="json") for m in _repository.list_all() if m.status == status
        ]
    }
