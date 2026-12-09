from typing import Protocol

from _00_python_foundations.machine import Machine


class MachineRepository(Protocol):
    def find_by_id(self, machine_id: str) -> Machine | None: ...

    def find_all(self) -> list[Machine]: ...


class InMemoryMachineRepository:
    def __init__(self, machines: list[Machine]) -> None:
        self._machines = {machine.id: machine for machine in machines}

    def find_by_id(self, machine_id: str) -> Machine | None:
        return self._machines.get(machine_id)

    def find_all(self) -> list[Machine]:
        return list(self._machines.values())
