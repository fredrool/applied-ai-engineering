import pytest
from pydantic import ValidationError

from nexora_langchain.schemas import MachineQuery


def test_query_fields_are_independently_optional() -> None:
    assert MachineQuery().model_dump() == {"machine_id": None, "measurement": None}
    assert MachineQuery(machine_id="XYZ-999").measurement is None
    assert MachineQuery(measurement="temperature").machine_id is None
    assert MachineQuery(machine_id=None, measurement=None) == MachineQuery()


def test_valid_query_normalizes_machine_id() -> None:
    assert MachineQuery(machine_id="rob-001", measurement="vibration").model_dump() == {
        "machine_id": "ROB-001",
        "measurement": "vibration",
    }


@pytest.mark.parametrize(
    "data",
    [
        {"machine_id": "AB-001"},
        {"machine_id": "CNC001"},
        {"machine_id": "ABC-12"},
        {"machine_id": "ROB-0001"},
        {"machine_id": "12C-123"},
        {"measurement": "pressure"},
        {"measurement": "status", "reading": "RUNNING"},
    ],
)
def test_invalid_query(data: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        MachineQuery.model_validate(data)
