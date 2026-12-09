from _00_python_foundations.machine import Machine, MachineStatus
from _00_python_foundations.machine_repository import InMemoryMachineRepository
from _00_python_foundations.machine_service import MachineService


def main() -> None:
    machines = [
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

    repository = InMemoryMachineRepository(machines)
    service = MachineService(repository)

    machine = service.get_machine_status("PK-201")

    if machine is not None:
        print(f"Machine: {machine.name}")
        print(f"Status: {machine.status}")
        print(f"Temperature: {machine.temperature}")

    print("\nOperational machines:")

    for machine in service.get_operational_machines():
        print(f"- {machine.id}: {machine.name}")
