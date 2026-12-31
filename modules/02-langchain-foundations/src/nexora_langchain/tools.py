from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel

from nexora_langchain.machines import MachineId, MachineRepository, MachineService, MachineStatus

service = MachineService(MachineRepository())


@tool
def get_machine_status(machine_id: MachineId) -> dict:
    """Look up one simulated machine by ID (e.g. CNC-001) for status, temperature and vibration."""
    machine = service.get_machine_status(machine_id)
    if machine is None:
        return {"simulated": True, "machine_id": machine_id, "found": False}
    return {"simulated": True, "found": True, "machine": machine.model_dump(mode="json")}


@tool
def list_machines() -> dict:
    """List every simulated Nexora machine with its status, temperature and vibration."""
    return {
        "simulated": True,
        "machines": [m.model_dump(mode="json") for m in service.list_machines()],
    }


@tool
def get_machines_by_status(status: MachineStatus) -> dict:
    """Find simulated machines matching one operating status, such as FAULT or MAINTENANCE."""
    matches = service.get_machines_by_status(status)
    return {"simulated": True, "machines": [m.model_dump(mode="json") for m in matches]}


MACHINE_TOOLS = [get_machine_status, list_machines, get_machines_by_status]


def input_schema(item: BaseTool) -> dict:
    schema = item.get_input_schema()
    if issubclass(schema, BaseModel):
        return schema.model_json_schema()
    return schema.schema()
