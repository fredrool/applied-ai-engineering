from _00_python_foundations.exceptions import MachineNotFoundError
from _00_python_foundations.machine import Machine
from _00_python_foundations.machine_repository import MachineRepository


class MachineService:
    def __init__(self, repository: MachineRepository) -> None:
        self._repository = repository

    def get_machine_status(self, machine_id: str) -> Machine | None:
        return self._repository.find_by_id(machine_id)

    def get_operational_machines(self) -> list[Machine]:
        return [machine for machine in self._repository.find_all() if machine.is_operational()]

    def require_machine(self, machine_id: str) -> Machine:
        machine = self._repository.find_by_id(machine_id)

        if machine is None:
            raise MachineNotFoundError(machine_id)

        return machine
