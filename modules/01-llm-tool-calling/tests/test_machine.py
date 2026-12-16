import pytest
from pydantic import ValidationError

from nexora_tool_calling.domain.machine import Machine, MachineStatus


def test_valid_machine() -> None:
    machine = Machine(
        machine_id=" CNC-001 ",
        machine_type="CNC Milling",
        status=MachineStatus.RUNNING,
        temperature_celsius=52.0,
        vibration_mm_s=1.2,
    )

    assert machine.machine_id == "CNC-001"
    assert machine.status is MachineStatus.RUNNING


@pytest.mark.parametrize(
    "field, value",
    [
        ("status", "UNKNOWN"),
        ("vibration_mm_s", -0.1),
        ("machine_id", "  "),
        ("machine_type", ""),
        ("temperature_celsius", -274.0),
        ("temperature_celsius", float("nan")),
        ("vibration_mm_s", float("inf")),
    ],
)
def test_invalid_machine_field(field: str, value: object) -> None:
    data = {
        "machine_id": "CNC-001",
        "machine_type": "CNC Milling",
        "status": "RUNNING",
        "temperature_celsius": 52.0,
        "vibration_mm_s": 1.2,
    }
    with pytest.raises(ValidationError) as error:
        Machine.model_validate({**data, field: value})

    assert error.value.errors()[0]["loc"] == (field,)
