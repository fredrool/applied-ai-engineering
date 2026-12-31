from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class MachineQuery(BaseModel):
    """Extract the machine and measurement requested in one question."""

    model_config = ConfigDict(extra="forbid")

    machine_id: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z]{3}-[0-9]{3}$",
        description="One explicit ID such as ROB-001, or null if missing or ambiguous.",
    )
    measurement: Literal["temperature", "vibration", "status"] | None = Field(
        default=None,
        description="Requested measurement in English, or null if unclear. Never a reading.",
    )

    @field_validator("machine_id")
    @classmethod
    def normalize_id(cls, value: str | None) -> str | None:
        return value.upper() if value is not None else None
