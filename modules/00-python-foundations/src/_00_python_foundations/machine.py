from dataclasses import dataclass
from enum import StrEnum


class MachineStatus(StrEnum):
    RUNNING = "running"
    STOPPED = "stopped"
    MAINTENANCE = "maintenance"
    ERROR = "error"


@dataclass
class Machine:
    id: str
    name: str
    status: MachineStatus
    temperature: float
    location: str

    def is_operational(self) -> bool:
        return self.status == MachineStatus.RUNNING
