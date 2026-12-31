import json

import pytest
from pydantic import ValidationError

from nexora_langchain.machines import MachineRepository, MachineService, MachineStatus
from nexora_langchain.tools import (
    MACHINE_TOOLS,
    get_machine_status,
    get_machines_by_status,
    input_schema,
    list_machines,
)


def test_service_read_only_snapshot() -> None:
    service = MachineService(MachineRepository())
    machine = service.get_machine_status("cnc-001")
    assert machine is not None
    assert machine.machine_id == "CNC-001"
    assert service.get_machine_status("XYZ-999") is None
    with pytest.raises(ValidationError):
        service.get_machine_status("CNC-1")
    with pytest.raises(ValidationError):
        machine.temperature_c = 100
    assert [
        (m.machine_id, m.status, m.temperature_c, m.vibration_mm_s) for m in service.list_machines()
    ] == [
        ("CNC-001", "RUNNING", 52.0, 1.2),
        ("CNC-002", "MAINTENANCE", 24.0, 0.0),
        ("CNC-003", "FAULT", 87.0, 8.4),
        ("ROB-001", "RUNNING", 41.0, 0.8),
        ("PKG-001", "IDLE", 28.0, 0.0),
    ]


def test_lookup() -> None:
    result = get_machine_status.invoke({"machine_id": "rob-001"})
    assert json.loads(json.dumps(result)) == {
        "simulated": True,
        "found": True,
        "machine": {
            "machine_id": "ROB-001",
            "status": "RUNNING",
            "temperature_c": 41.0,
            "vibration_mm_s": 0.8,
        },
    }
    assert get_machine_status.invoke({"machine_id": "xyz-999"}) == {
        "simulated": True,
        "found": False,
        "machine_id": "XYZ-999",
    }
    with pytest.raises(ValidationError):
        get_machine_status.invoke({"machine_id": "CNC001"})
    with pytest.raises(ValidationError):
        get_machines_by_status.invoke({"status": "OFFLINE"})


@pytest.mark.parametrize("status", list(MachineStatus))
def test_status_filter(status: MachineStatus) -> None:
    snapshot = json.loads(json.dumps(list_machines.invoke({})))
    assert snapshot["simulated"] is True
    assert len(snapshot["machines"]) == 5
    matching = [m for m in snapshot["machines"] if m["status"] == status.value]
    assert matching
    result = get_machines_by_status.invoke({"status": status.value})
    assert json.loads(json.dumps(result)) == {"simulated": True, "machines": matching}


def test_generated_schemas() -> None:
    schemas = {item.name: input_schema(item) for item in MACHINE_TOOLS}
    assert set(schemas) == {"list_machines", "get_machine_status", "get_machines_by_status"}
    assert schemas["list_machines"]["properties"] == {}
    lookup = schemas["get_machine_status"]
    assert lookup["required"] == ["machine_id"]
    assert lookup["properties"]["machine_id"]["pattern"]
    filtered = schemas["get_machines_by_status"]
    assert filtered["required"] == ["status"]
    assert filtered["$defs"]["MachineStatus"]["enum"] == [s.value for s in MachineStatus]
