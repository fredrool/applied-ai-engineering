import json

import pytest

from nexora_tool_calling.domain.machine import MachineStatus
from nexora_tool_calling.tools.handlers import (
    get_machine_status,
    get_machines_by_status,
    list_machines,
)
from nexora_tool_calling.tools.registry import dispatch


def test_machine_handlers() -> None:
    machine = get_machine_status("cnc-003")
    assert machine == {
        "machine_id": "CNC-003",
        "machine_type": "CNC Lathe",
        "status": "FAULT",
        "temperature_celsius": 87.0,
        "vibration_mm_s": 8.4,
    }
    all_machines = list_machines()["machines"]
    assert len(all_machines) == 5
    assert machine in all_machines
    running = get_machines_by_status(MachineStatus.RUNNING)["machines"]
    assert [m["machine_id"] for m in running] == ["CNC-001", "ROB-001"]
    assert json.loads(json.dumps(all_machines)) == all_machines


def test_dispatch_registered_handlers() -> None:
    assert dispatch("list_machines", {}) == list_machines()
    assert dispatch("get_machine_status", {"machine_id": "CNC-001"}) == get_machine_status(
        "CNC-001"
    )
    assert dispatch("get_machines_by_status", {"status": "IDLE"}) == get_machines_by_status(
        MachineStatus.IDLE
    )


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("list_machines", {"extra": 1}),
        ("list_machines", []),
        ("get_machine_status", {}),
        ("get_machine_status", {"machine_id": "  "}),
        ("get_machine_status", {"machine_id": 42}),
        ("get_machines_by_status", {"status": "BROKEN"}),
        ("get_machines_by_status", {"status": "IDLE", "extra": True}),
    ],
)
def test_invalid_arguments(name: str, arguments: object) -> None:
    error = dispatch(name, arguments)["error"]
    assert error["code"] == "INVALID_ARGUMENTS"
    assert error["message"]
