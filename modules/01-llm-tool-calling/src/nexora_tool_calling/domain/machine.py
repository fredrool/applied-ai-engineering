from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class MachineStatus(StrEnum):
    RUNNING = "RUNNING"
    IDLE = "IDLE"
    MAINTENANCE = "MAINTENANCE"
    FAULT = "FAULT"


class Machine(BaseModel):
    model_config = ConfigDict(frozen=True, str_strip_whitespace=True, allow_inf_nan=False)

    machine_id: str = Field(min_length=1)
    machine_type: str = Field(min_length=1)
    status: MachineStatus
    temperature_celsius: float = Field(ge=-273.15)
    vibration_mm_s: float = Field(ge=0)
