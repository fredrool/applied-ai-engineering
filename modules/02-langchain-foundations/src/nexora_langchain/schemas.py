from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from nexora_langchain.machines import MachineId


class MachineQuery(BaseModel):
    """Extract the machine and measurement requested in one question."""

    model_config = ConfigDict(extra="forbid")

    machine_id: MachineId | None = Field(
        default=None,
        description="One explicit ID such as ROB-001, or null if missing or ambiguous.",
    )
    measurement: Literal["temperature", "vibration", "status"] | None = Field(
        default=None,
        description="Requested measurement in English, or null if unclear. Never a reading.",
    )
