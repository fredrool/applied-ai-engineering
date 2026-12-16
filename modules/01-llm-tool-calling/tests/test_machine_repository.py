import pytest

from nexora_tool_calling.domain.machine import MachineStatus
from nexora_tool_calling.repositories.machine_repository import MachineRepository


@pytest.mark.parametrize("machine_id", ["CNC-003", "cnc-003", "CnC-003"])
def test_get_by_id(machine_id: str) -> None:
    machine = MachineRepository().get_by_id(machine_id)

    assert machine is not None
    assert machine.machine_id == "CNC-003"
    assert machine.status is MachineStatus.FAULT


def test_unknown_machine() -> None:
    assert MachineRepository().get_by_id("CNC-999") is None


def test_list_all() -> None:
    machines = MachineRepository().list_all()

    assert [
        (m.machine_id, m.machine_type, m.status.value, m.temperature_celsius, m.vibration_mm_s)
        for m in machines
    ] == [
        ("CNC-001", "CNC Milling", "RUNNING", 52.0, 1.2),
        ("CNC-002", "CNC Milling", "MAINTENANCE", 24.0, 0.0),
        ("CNC-003", "CNC Lathe", "FAULT", 87.0, 8.4),
        ("ROB-001", "Robotic Arm", "RUNNING", 41.0, 0.8),
        ("PKG-001", "Packaging", "IDLE", 28.0, 0.0),
    ]


def test_clearing_returned_list_preserves_repository() -> None:
    repository = MachineRepository()
    repository.list_all().clear()

    assert len(repository.list_all()) == 5
