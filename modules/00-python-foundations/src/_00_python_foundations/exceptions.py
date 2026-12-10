class NexoraError(Exception):
    """Base exception for Nexora business errors."""


class MachineNotFoundError(NexoraError):
    def __init__(self, machine_id: str) -> None:
        self.machine_id = machine_id
        super().__init__(f"Machine '{machine_id}' not found")
