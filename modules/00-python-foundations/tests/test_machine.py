import pytest

from _00_python_foundations.machine import Machine, MachineStatus


@pytest.mark.parametrize(
    "status, expected",
    [
        (MachineStatus.RUNNING, True),
        (MachineStatus.STOPPED, False),
        (MachineStatus.MAINTENANCE, False),
        (MachineStatus.ERROR, False),
    ],
)
def test_machine_operational_status(
    status: MachineStatus,
    expected: bool,
) -> None:
    machine = Machine(
        id="CV-102",
        name="Conveyor Belt",
        status=status,
        temperature=42.5,
        location="Production Line 3",
    )

    assert machine.is_operational() == expected
