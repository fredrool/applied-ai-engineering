import pytest
from pydantic import ValidationError

from _00_python_foundations.schemas import GetMachineStatusInput


def test_valid_machine_id() -> None:
    data = GetMachineStatusInput(machine_id="CV-102")

    assert data.machine_id == "CV-102"


@pytest.mark.parametrize(
    "machine_id",
    [
        "",
        "INVALID",
        "cv-102",
        "CV102",
        "CV-12",
    ],
)
def test_invalid_machine_id(machine_id: str) -> None:
    with pytest.raises(ValidationError):
        GetMachineStatusInput(machine_id=machine_id)
