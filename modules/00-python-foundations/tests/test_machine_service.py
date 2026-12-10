import pytest

from _00_python_foundations.exceptions import MachineNotFoundError
from _00_python_foundations.machine import MachineStatus
from _00_python_foundations.machine_service import MachineService


def test_get_machine_status(
    service: MachineService,
) -> None:
    machine = service.get_machine_status("PK-201")

    assert machine is not None
    assert machine.status == MachineStatus.ERROR


def test_get_unknown_machine_status(
    service: MachineService,
) -> None:
    assert service.get_machine_status("UNKNOWN") is None


def test_get_operational_machines(
    service: MachineService,
) -> None:
    machines = service.get_operational_machines()

    assert len(machines) == 2
    assert all(machine.is_operational() for machine in machines)

    assert {machine.id for machine in machines} == {
        "CV-102",
        "MX-301",
    }


def test_require_existing_machine(
    service: MachineService,
) -> None:
    machine = service.require_machine("CV-102")

    assert machine.id == "CV-102"


def test_require_unknown_machine(
    service: MachineService,
) -> None:
    with pytest.raises(MachineNotFoundError) as exc_info:
        service.require_machine("UNKNOWN")

    assert exc_info.value.machine_id == "UNKNOWN"
