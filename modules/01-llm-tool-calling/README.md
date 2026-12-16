# Module 01 — LLM & Tool Calling

[Explore the 10 phases and their learning objectives](PHASES.md)

## Objective

Phase 5 shows how a model requests manufacturing data through Boto3's
synchronous Bedrock Runtime `converse` method. The assistant answers general
questions directly. For machine questions, the CLI displays the model's
requested tools and arguments. It never executes them or reads the repository.

## Tool definitions

`tools/definitions.py` supplies the three specifications in `toolConfig.tools`.
Automatic selection (`toolChoice={"auto": {}}`) lets the model decide whether
to request tools. Each input is a JSON object with no additional properties.

| Tool | Required input | Purpose |
| --- | --- | --- |
| `get_machine_status` | `machine_id` (string) | Status and sensor readings for one machine |
| `list_machines` | None, send `{}` | Status and sensor readings for every machine |
| `get_machines_by_status` | `status` (string) | All machines with the specified status |

The status enum comes from `MachineStatus` and accepts `RUNNING`, `IDLE`,
`MAINTENANCE`, or `FAULT`. The schemas describe expected inputs. Model-generated
arguments still need validation before any future execution.

## Machine repository

`domain/machine.py` defines an immutable Pydantic model. IDs and machine types
must contain non-whitespace text. Readings must be finite, temperatures must
be at least −273.15 °C, and vibration must be nonnegative.

`repositories/machine_repository.py` stores five fictional snapshots in memory.
`list_all()` returns a fresh list in the order shown below.

| Machine ID | Machine type | Status | Temperature (°C) | Vibration (mm/s) |
| --- | --- | --- | ---: | ---: |
| CNC-001 | CNC Milling | RUNNING | 52 | 1.2 |
| CNC-002 | CNC Milling | MAINTENANCE | 24 | 0.0 |
| CNC-003 | CNC Lathe | FAULT | 87 | 8.4 |
| ROB-001 | Robotic Arm | RUNNING | 41 | 0.8 |
| PKG-001 | Packaging | IDLE | 28 | 0.0 |

After setup, try a case-insensitive lookup in a Python session started with
`uv run --locked python`. This example runs locally without AWS credentials.

```python
from nexora_tool_calling.repositories.machine_repository import MachineRepository

repository = MachineRepository()
machine = repository.get_by_id("cnc-003")
if machine is not None:
    print(machine.machine_id, machine.status)  # CNC-003 FAULT

assert repository.get_by_id("UNKNOWN") is None
assert len(repository.list_all()) == 5
```

## Setup

Install Python 3.12 and uv. Run these PowerShell commands from
`modules/01-llm-tool-calling/` to create the module's own `.venv` from
`uv.lock` using the system interpreter.

```powershell
uv sync --locked --no-managed-python --no-python-downloads
```

## AWS prerequisites for a live invocation

- Use an AWS account with access to the selected model or inference profile
  from the configured region. The default targets a US inference profile.
- Ensure your AWS identity has `bedrock:InvokeModel` permission for the
  inference profile, its destination models, and the applicable Bedrock project.
- Configure credentials through the standard Boto3 credential provider chain.
  For an existing AWS IAM Identity Center profile, replace the example profile
  name below and sign in using the AWS CLI. Keep credentials out of source files.

```powershell
$env:AWS_PROFILE = "your-profile"
aws sso login --profile $env:AWS_PROFILE
```

## Configuration

All three settings are optional. The following PowerShell assignments show
their defaults and apply only to the current session.

```powershell
$env:AWS_REGION = "us-east-1"
$env:BEDROCK_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
$env:BEDROCK_MAX_TOKENS = "512"
```

Pydantic validates the settings before the client is created. Region and model
ID must be nonempty. The output token limit must be a positive integer.

## Run the application

Each question sends a live Bedrock request and may incur AWS charges.
Use fictional examples and keep confidential data out of the conversation.

```powershell
uv run --locked 01-llm-tool-calling
```

Try these lines one at a time. The first two demonstrate a normal conversation.
After the reset, each question targets a different tool.

```text
What is predictive maintenance?
How could we apply it to a conveyor belt?
/reset
What is the status of CNC-001?
List all machines and their readings.
Which machines are in maintenance?
/exit
```

When Bedrock returns `stopReason="tool_use"`, the CLI prints each `toolUse`
block as JSON. For example, the first machine question might produce the
following request. The ID varies by invocation.

```text
Tool request (not executed)
{
  "toolUseId": "example-1",
  "name": "get_machine_status",
  "input": {
    "machine_id": "CNC-001"
  }
}
```

Empty lines are ignored. Use `/reset` to clear the local history while keeping
the system prompt. Use `/exit`, Ctrl+C, or end-of-input to close the session.

## How conversation history works

Each request sends the system prompt separately in `system` and the entire
ordered conversation in `messages`, including the latest user question.
For normal answers, the application stores the complete `output.message` and
prints its text blocks. A tool request would require a matching `toolResult`
before the conversation could continue. Since this phase produces no results,
the CLI discards the pending user message and skips storing the assistant's
request. The next question continues from the last completed turn.

After each invocation the CLI shows input and output token counts from `usage`
and the service-reported latency in milliseconds from `metrics.latencyMs`.
Input token counts can grow as the history grows. The application never saves
history to disk, summarizes it, or truncates it. Use `/reset` to start fresh
if the conversation approaches the model's context limit.

## Code quality and tests

The tests mock Boto3 client creation and require no AWS credentials or network
access to Bedrock.

```powershell
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
uv run --locked pytest -v
```
