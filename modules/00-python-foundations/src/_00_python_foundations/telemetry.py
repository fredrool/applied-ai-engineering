import asyncio


async def fetch_temperature(machine_id: str) -> float:
    temperatures = {
        "CV-102": 42.5,
        "PK-201": 85.2,
        "MX-301": 38.1,
    }

    # Simulate a remote API request
    await asyncio.sleep(1)

    return temperatures[machine_id]


async def fetch_sequential(
    machine_ids: list[str],
) -> list[float]:
    results = []

    for machine_id in machine_ids:
        temperature = await fetch_temperature(machine_id)
        results.append(temperature)

    return results


async def fetch_concurrent(
    machine_ids: list[str],
) -> list[float]:
    return await asyncio.gather(*(fetch_temperature(machine_id) for machine_id in machine_ids))


async def fetch_with_retry(
    machine_id: str,
    max_attempts: int = 3,
    timeout: float = 2.0,
) -> float:
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    for attempt in range(max_attempts):
        try:
            async with asyncio.timeout(timeout):
                return await fetch_temperature(machine_id)

        except TimeoutError:
            if attempt == max_attempts - 1:
                raise

            delay = 0.5 * (2**attempt)

            print(f"Retrying in {delay}s...")
            await asyncio.sleep(delay)

    raise RuntimeError("Unexpected retry loop termination")
