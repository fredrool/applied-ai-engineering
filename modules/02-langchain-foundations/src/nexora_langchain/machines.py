from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, validate_call

MachineId = Annotated[str, Field(pattern=r"^[A-Za-z]{3}-[0-9]{3}$"), AfterValidator(str.upper)]


class MachineStatus(StrEnum):
    RUNNING = "RUNNING"
    MAINTENANCE = "MAINTENANCE"
    FAULT = "FAULT"
    IDLE = "IDLE"


class Machine(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    machine_id: MachineId
    status: MachineStatus
    temperature_c: float
    vibration_mm_s: float = Field(ge=0)


class MachineRepository:
    """Read-only snapshot of the five simulated Nexora machines."""

    records = (
        Machine(
            machine_id="CNC-001", status=MachineStatus.RUNNING, temperature_c=52, vibration_mm_s=1.2
        ),
        Machine(
            machine_id="CNC-002",
            status=MachineStatus.MAINTENANCE,
            temperature_c=24,
            vibration_mm_s=0,
        ),
        Machine(
            machine_id="CNC-003", status=MachineStatus.FAULT, temperature_c=87, vibration_mm_s=8.4
        ),
        Machine(
            machine_id="ROB-001", status=MachineStatus.RUNNING, temperature_c=41, vibration_mm_s=0.8
        ),
        Machine(
            machine_id="PKG-001", status=MachineStatus.IDLE, temperature_c=28, vibration_mm_s=0
        ),
    )

    def find(self, machine_id: str) -> Machine | None:
        return next((m for m in self.records if m.machine_id == machine_id), None)


class MachineService:
    def __init__(self, repository: MachineRepository) -> None:
        self._repository = repository

    @validate_call
    def get_machine_status(self, machine_id: MachineId) -> Machine | None:
        return self._repository.find(machine_id)

    def list_machines(self) -> tuple[Machine, ...]:
        return self._repository.records

    @validate_call
    def get_machines_by_status(self, status: MachineStatus) -> tuple[Machine, ...]:
        return tuple(m for m in self.list_machines() if m.status == status)
