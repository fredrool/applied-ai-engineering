from pydantic import BaseModel, Field


class GetMachineStatusInput(BaseModel):
    machine_id: str = Field(
        pattern=r"^[A-Z]{2}-[0-9]{3}$",
        description="Unique identifier of an industrial machine",
        examples=["CV-102", "PK-201"],
    )
