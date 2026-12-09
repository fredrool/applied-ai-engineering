from _00_python_foundations.machine import MachineStatus
from _00_python_foundations.machine_repository import InMemoryMachineRepository


def test_find_existing_machine(
    repository: InMemoryMachineRepository,
) -> None:
    machine = repository.find_by_id("CV-102")

    assert machine is not None
    assert machine.name == "Conveyor Belt"
    assert machine.status == MachineStatus.RUNNING


def test_find_unknown_machine(
    repository: InMemoryMachineRepository,
) -> None:
    machine = repository.find_by_id("UNKNOWN")

    assert machine is None


def test_find_all_machines(
    repository: InMemoryMachineRepository,
) -> None:
    machines = repository.find_all()

    assert len(machines) == 3

    assert {machine.id for machine in machines} == {
        "CV-102",
        "PK-201",
        "MX-301",
    }
