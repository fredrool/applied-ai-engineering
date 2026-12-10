# Module 00 — Python Foundations

## Objective

Establish the Python development environment and foundational engineering patterns required for the Applied AI Engineering roadmap.

## Concepts Covered

- Python packages and src layout
- Virtual environments and dependency management with uv
- Type hints
- Dataclasses and enumerations
- Protocols and structural typing
- Repository Pattern
- Dependency injection
- Dictionary, list, and set comprehensions
- Pytest and parameterized tests
- Pytest fixtures
- Pydantic runtime validation
- JSON Schema generation
- Custom exceptions and error handling
- Async/await and concurrent execution
- Timeouts, retries, and exponential backoff

## Business Context

This module introduces the equipment domain of Nexora Manufacturing through synthetic industrial machine data and simulated telemetry.

## Setup

```shell
uv sync --locked
```

## Run the Application

```shell
uv run 00-python-foundations
```

## Run the Async Demonstration

```shell
uv run python -m _00_python_foundations.async_demo
```

## Run Tests

```shell
uv run pytest -v
```

## Code Quality

```shell
uv run ruff check .
uv run ruff format --check .
```

## Limitations

- Equipment data is stored in memory.
- Telemetry requests are simulated.
- No external industrial systems are connected.
- Retry policies are intentionally simplified for educational purposes.
- No LLM integration is included in this module.

## Next Module

Module 01 introduces native LLM integration and tool calling using AWS Bedrock.