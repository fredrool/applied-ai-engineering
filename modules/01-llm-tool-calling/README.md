# Module 01 — LLM & Tool Calling

[Explore the 10 phases and their learning objectives](PHASES.md)

## Objective

Phase 7 adds error handling to the synchronous Bedrock Converse loop. The model
can answer general questions directly or use three read-only Python tools to
query the simulated Nexora machine repository.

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
`MAINTENANCE`, or `FAULT`. The schemas describe expected inputs to the model.
`tools/registry.py` independently checks the tool name against an explicit
mapping and uses Pydantic's `validate_call` to validate arguments before
running the handler. Extra arguments, invalid statuses, and blank IDs fail
validation. Handlers serialize records with `model_dump(mode="json")`.

## Synchronous execution loop

1. `agent.py` stages the user question and calls Bedrock with the full history,
   system prompt, and tool configuration.
2. On `tool_use`, the agent keeps the complete assistant message and runs
   every requested tool sequentially, in content block order.
3. Each `toolResult` carries the original `toolUseId`, a status, and JSON data.
   An unknown machine, unknown tool, or invalid input produces an error result
   for that request. Other requests in the same batch can still succeed.
4. The agent groups the results into one user-role message and calls Bedrock
   again. The model can request another round or finish with `end_turn`.
5. Only a completed turn is added to the session. An unexpected stop reason,
   an API failure, or reaching 10 invocations without a final answer leaves
   the previous conversation intact. A final answer on call 10 is accepted.

## Recovering from errors

Each failed tool returns a `toolResult` with its original `toolUseId`,
`status="error"`, and a JSON object containing `error.code` and `error.message`.
The model can correct its next request within the same turn. Tool errors
exclude raw exceptions and stack traces.

| Code | Meaning | Possible next step |
| --- | --- | --- |
| `UNKNOWN_TOOL` | The name is outside the registry. | Select a registered tool. |
| `INVALID_ARGUMENTS` | The input violates the tool contract. | Use the expected fields and allowed status values. |
| `MACHINE_NOT_FOUND` | The repository has no matching ID. | Ask for the correct machine ID. |
| `TOOL_EXECUTION_FAILED` | The handler raised an unexpected exception. | Explain that the lookup failed. |

The agent checks the entire request batch before dispatch. A missing or duplicate
ID makes correlation unreliable, so the turn fails before any tool runs.
Malformed messages, empty final answers, pending tools on `end_turn`, and
unexpected stop reasons such as `max_tokens` also fail the turn. The CLI keeps
the last completed conversation and accepts another question.

Botocore uses standard retries with up to **3 total attempts per invocation**,
including the first attempt. The connection timeout is 5 seconds and the read
timeout is 60 seconds. SDK retries do not count as separate agent invocations.
The application never retries an AWS error itself. After throttling, wait before
resubmitting. For access or credential failures, check permissions or refresh
the AWS session. If client initialization fails, fix the configuration and restart.

The system prompt asks the model to distinguish readings from interpretations.
For example, it can report a temperature of 87 °C. Without applicable limits,
it cannot infer overheating or safe operation from that reading alone. This
guidance is prompt-based and the application does not verify generated claims.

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

Each question can make up to 10 live Bedrock calls and may incur AWS charges.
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

The CLI prints each request and its execution result before the final answer.
For example, the first machine question might produce this pair. The ID
varies by invocation.

```text
Tool request
{
  "toolUseId": "example-1",
  "name": "get_machine_status",
  "input": {
    "machine_id": "CNC-001"
  }
}
Tool result
{
  "toolUseId": "example-1",
  "status": "success",
  "content": [
    {
      "json": {
        "machine_id": "CNC-001",
        "machine_type": "CNC Milling",
        "status": "RUNNING",
        "temperature_celsius": 52.0,
        "vibration_mm_s": 1.2
      }
    }
  ]
}
```

Empty lines are ignored. Use `/reset` to clear the local history while keeping
the system prompt. Use `/exit`, Ctrl+C, or end-of-input to close the session.

## How conversation history works

Each request sends the system prompt separately in `system` and the entire
ordered conversation in `messages`, including the latest user question.
Completed turns include all native assistant content blocks and tool results.
Follow-up questions can refer to those records until the session ends or
you use `/reset`.

After each turn the CLI shows attempted invocations, total input and output
tokens, and the sum of Bedrock's reported latencies (`metrics.latencyMs`).
Only received responses contribute tokens and latency. Local tool execution
time is excluded.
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
