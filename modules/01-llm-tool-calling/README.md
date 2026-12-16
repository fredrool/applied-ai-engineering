# Module 01 — LLM & Tool Calling

## Objective

Build a Nexora Manufacturing assistant that can answer questions about machine
status using native tool calling through the Amazon Bedrock Converse API.
The planned implementation will use Boto3 for AWS requests and Pydantic to
validate tool arguments before execution.

The current entry point only prints the module banner. It makes no AWS calls,
requires no credentials, and does not query machines or execute tools.

## Setup

Install Python 3.12 and uv. Run these PowerShell commands from
`modules/01-llm-tool-calling/` to create the module's own `.venv` from
`uv.lock` using the system interpreter.

```powershell
uv sync --locked --no-managed-python --no-python-downloads
```

## Run the application

```powershell
uv run --locked 01-llm-tool-calling
```

Expected output

```text
Nexora Manufacturing — LLM & Tool Calling
```

## Code quality and tests

```powershell
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
uv run --locked pytest -v
```
