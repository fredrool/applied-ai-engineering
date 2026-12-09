import pytest

from _00_python_foundations.machine import Machine, MachineStatus
from _00_python_foundations.machine_repository import InMemoryMachineRepository
from _00_python_foundations.machine_service import MachineService


@pytest.fixture
def machines() -> list[Machine]:
    return [
        Machine(
            id="CV-102",
            name="Conveyor Belt",
            status=MachineStatus.RUNNING,
            temperature=42.5,
            location="Production Line 3",
        ),
        Machine(
            id="PK-201",
            name="Packaging Machine",
            status=MachineStatus.ERROR,
            temperature=85.2,
            location="Production Line 1",
        ),
        Machine(
            id="MX-301",
            name="Industrial Mixer",
            status=MachineStatus.RUNNING,
            temperature=38.1,
            location="Production Line 2",
        ),
    ]


@pytest.fixture
def repository(
    machines: list[Machine],
) -> InMemoryMachineRepository:
    return InMemoryMachineRepository(machines)


@pytest.fixture
def service(
    repository: InMemoryMachineRepository,
) -> MachineService:
    return MachineService(repository)
