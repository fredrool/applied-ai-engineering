import pytest

from _00_python_foundations.telemetry import (
    fetch_concurrent,
    fetch_sequential,
    fetch_temperature,
    fetch_with_retry,
)


@pytest.mark.asyncio
async def test_fetch_temperature() -> None:
    result = await fetch_temperature("CV-102")

    assert result == 42.5


@pytest.mark.asyncio
async def test_concurrent_results() -> None:
    ids = ["CV-102", "PK-201", "MX-301"]

    sequential = await fetch_sequential(ids)
    concurrent = await fetch_concurrent(ids)

    assert concurrent == sequential


@pytest.mark.asyncio
async def test_fetch_with_retry_success() -> None:
    result = await fetch_with_retry("CV-102")

    assert result == 42.5


@pytest.mark.asyncio
async def test_fetch_with_retry_timeout() -> None:
    with pytest.raises(TimeoutError):
        await fetch_with_retry(
            "CV-102",
            max_attempts=2,
            timeout=0.01,
        )
