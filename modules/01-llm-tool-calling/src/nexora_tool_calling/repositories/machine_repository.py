from nexora_tool_calling.domain.machine import Machine, MachineStatus


class MachineRepository:
    def __init__(self) -> None:
        machines = [
            Machine(
                machine_id="CNC-001",
                machine_type="CNC Milling",
                status=MachineStatus.RUNNING,
                temperature_celsius=52.0,
                vibration_mm_s=1.2,
            ),
            Machine(
                machine_id="CNC-002",
                machine_type="CNC Milling",
                status=MachineStatus.MAINTENANCE,
                temperature_celsius=24.0,
                vibration_mm_s=0.0,
            ),
            Machine(
                machine_id="CNC-003",
                machine_type="CNC Lathe",
                status=MachineStatus.FAULT,
                temperature_celsius=87.0,
                vibration_mm_s=8.4,
            ),
            Machine(
                machine_id="ROB-001",
                machine_type="Robotic Arm",
                status=MachineStatus.RUNNING,
                temperature_celsius=41.0,
                vibration_mm_s=0.8,
            ),
            Machine(
                machine_id="PKG-001",
                machine_type="Packaging",
                status=MachineStatus.IDLE,
                temperature_celsius=28.0,
                vibration_mm_s=0.0,
            ),
        ]
        self._machines = {machine.machine_id.upper(): machine for machine in machines}

    def get_by_id(self, machine_id: str) -> Machine | None:
        return self._machines.get(machine_id.upper())

    def list_all(self) -> list[Machine]:
        return list(self._machines.values())
