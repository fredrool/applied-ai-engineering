import asyncio
from time import perf_counter

from _00_python_foundations.telemetry import (
    fetch_concurrent,
    fetch_sequential,
)


async def main() -> None:
    machine_ids = ["CV-102", "PK-201", "MX-301"]

    start = perf_counter()
    results = await fetch_sequential(machine_ids)
    elapsed = perf_counter() - start

    print(f"Sequential: {results}")
    print(f"Duration: {elapsed:.2f}s")

    start = perf_counter()
    results = await fetch_concurrent(machine_ids)
    elapsed = perf_counter() - start

    print(f"Concurrent: {results}")
    print(f"Duration: {elapsed:.2f}s")


if __name__ == "__main__":
    asyncio.run(main())
