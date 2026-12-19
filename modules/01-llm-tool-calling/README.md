# Module 01 — LLM & Tool Calling

[Explore the 10 phases and their learning objectives](PHASES.md)

The Nexora assistant answers manufacturing questions and queries five simulated
machine records. Python controls which tools can run. Amazon Bedrock Converse
chooses whether to request them and writes the answer.

## Learning objectives

- Trace a native Boto3 Converse exchange across several tool rounds.
- Validate model-generated inputs and restrict execution to registered handlers.
- Keep completed conversation history consistent when a request fails.
- Use correlated events to distinguish service latency, SDK retries and local work.
- Test the Python control flow offline and assess model behavior separately.

## Architecture

```mermaid
flowchart TD
    CLI["Interactive CLI"] -->|question| A["Agent"]
    A <-->|read history and commit completed turns| C["Conversation"]
    A -->|system, messages, toolConfig| B["BedrockClient"]
    B <-->|Boto3 Converse| L["Amazon Bedrock"]
    B -->|assistant message and stop reason| A
    A -->|validated toolUse blocks| R["Registry and Pydantic validation"]
    R --> H["Read-only handlers"]
    H --> M["In-memory machine repository"]
    M -->|records| H
    H -->|JSON data| R
    R -->|data or error for each toolResult| A
    A -->|events and timings| O["Observability"]
    O -->|JSON lines| E["stderr"]
    A -->|answer, tool details and metrics| CLI
```

## Project structure

```text
01-llm-tool-calling/
|-- pyproject.toml, uv.lock, .python-version
|-- README.md, PHASES.md
|-- src/nexora_tool_calling/
|   |-- __main__.py, main.py       Package entry point and interactive CLI
|   |-- config.py, prompts.py      Settings and system instructions
|   |-- bedrock_client.py          Boto3 request construction and SDK policy
|   |-- agent.py, conversation.py  Turn execution and session history
|   |-- evaluate.py             Behavioral evaluation CLI
|   |-- observability.py           Event correlation and measurements
|   |-- domain/machine.py          Immutable records and status enum
|   |-- repositories/              Simulated machine snapshots
|   +-- tools/                     Definitions, registry and handlers
|-- tests/                         Offline Pytest suite
+-- evaluations/scenarios.json      Behavioral evaluation dataset
```

For a first run, start with [Setup](#setup). For offline validation, follow
[Code quality and tests](#code-quality-and-tests) after installing dependencies.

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

## Tool calling protocol

The system instructions travel in `system`, separately from the ordered
`messages`. A model request is a proposal. The application checks the message
and request IDs, then the registry checks the name and arguments. For example,
a `tool_use` response might supply this assistant message.

```json
{
  "role": "assistant",
  "content": [
    {"toolUse": {"toolUseId": "req-1", "name": "get_machine_status", "input": {"machine_id": "CNC-999"}}}
  ]
}
```

The agent keeps that message intact and adds the matching result under the
user role. The ID links a result to its specific request even when the same
tool appears twice. The next invocation can explain the missing record.

```json
{
  "role": "user",
  "content": [
    {
      "toolResult": {
        "toolUseId": "req-1",
        "status": "error",
        "content": [{"json": {"error": {"code": "MACHINE_NOT_FOUND", "message": "Machine ID not found."}}}]
      }
    }
  ]
}
```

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

A **tool error** is information the model can use to recover. A **failed turn**
ends the loop without committing any staged messages. Metrics survive either
outcome.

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
For example, suppose the first call requests a tool after two SDK retries.
The second call answers immediately using the tool result. This turn has
two agent iterations and four SDK attempts.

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

All four settings are optional. The following PowerShell assignments show
their defaults and apply only to the current session.

```powershell
$env:AWS_REGION = "us-east-1"
$env:BEDROCK_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
$env:BEDROCK_MAX_TOKENS = "512"
$env:NEXORA_LOG_LEVEL = "INFO"
```

Pydantic validates the Bedrock settings before the client is created. Region and model
ID must be nonempty. The output token limit must be a positive integer.

## Run the application

Each question can make up to 10 live Bedrock calls and may incur AWS charges.
Use fictional examples and keep confidential data out of the conversation.

```powershell
uv run --locked python -m nexora_tool_calling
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

Input token counts can grow as the history grows. The application never saves
history to disk, summarizes it, or truncates it. Use `/reset` to start fresh
if the conversation approaches the model's context limit.

## Observability

The CLI prints answers, tool requests and results, and a summary for each
completed or failed turn to stdout. These interactive details can contain
payloads. Keep stdout separate when collecting diagnostic logs. For example,
this PowerShell command saves stderr during a live session.

```powershell
uv run --locked python -m nexora_tool_calling 2> events.jsonl
```

The existing `uv run --locked 01-llm-tool-calling` command also works.
`NEXORA_LOG_LEVEL` controls only the application's diagnostic logger. The
default `INFO` includes all nine events. `WARNING` includes tool failures
and errors. `ERROR` includes failed invocations and failed turns. Unknown
levels fall back to `INFO`. The logger excludes prompts, history, credentials,
tool arguments, results, and exception messages.

Each JSON line has a UTC timestamp, a unique turn ID shared by the operations
in that turn, an operation ID, and a status. Match starts to outcomes using
`(turn_id, operation_id)`. A tool's `parent_id` identifies the invocation that
requested it. Its `tool_use_id` preserves Bedrock's original `toolUseId`.

| Start | Success | Error |
| --- | --- | --- |
| `agent_turn_started` | `agent_turn_completed` | `agent_turn_failed` |
| `llm_invocation_started` | `llm_invocation_completed` | `llm_invocation_failed` |
| `tool_execution_started` | `tool_execution_completed` | `tool_execution_failed` |

For example, a lookup can fail and the model can still answer successfully.
These two events belong to the same turn.

```json
{"timestamp":"2026-12-18T12:00:00.000000+00:00","event":"tool_execution_started","turn_id":"abc123","operation_id":"tool-1","status":"started","parent_id":"llm-1","name":"get_machine_status","tool_use_id":"req-1"}
{"timestamp":"2026-12-18T12:00:00.002000+00:00","event":"tool_execution_failed","turn_id":"abc123","operation_id":"tool-1","status":"error","parent_id":"llm-1","name":"get_machine_status","tool_use_id":"req-1","error_code":"MACHINE_NOT_FOUND","duration_ms":2.0}
```

### Reading the summary

- `duration_ms` on a turn measures the whole agent loop independently with
  `time.perf_counter()`. It includes history management and tool display.
- `client_ms` sums client invocation times, including SDK retries and response
  validation. `latency_ms` sums Bedrock's reported latencies. These intervals
  overlap, so adding them would double count time.
- `invocations` counts attempted Converse calls. `sdk_retries` sums SDK
  `RetryAttempts` from responses and AWS errors. Stop reasons follow call order.
- Input, output, cache read, and cache write tokens accumulate independently.
  A missing measurement appears as JSON `null` or CLI `n/a`. A confirmed zero
  stays zero. The `reported` counts identify partial sums. For example,
  `Cache read tokens: 80 (1/2)` means only one of two calls reported that field.
  Phase 7 validation still requires input tokens, output tokens and latency
  on a successful response.
- `tool_requests` counts dispatches, `tool_ms` sums dispatch times, and
  `tool_errors` includes recoverable failures. Invalid batches fail before dispatch.
- On failure, the final event and `agent.metrics` retain measurements even
  when the conversation rolls back. The next turn starts with fresh metrics.

## Code quality and tests

The tests mock Boto3 client creation and require no AWS credentials or network
access to Bedrock.

```powershell
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
uv run --locked python -m pytest -v
```

The tests exercise domain invariants, tool definitions and dispatch, native
message construction, multiple requests and rounds, the ten-call boundary,
rollback, CLI recovery and structured logs. Scripted Converse responses make
failure paths repeatable. A mocked clock checks exact durations. These tests
cannot establish how a particular model will choose tools or phrase an answer.

## Behavioral evaluation runner

Run these commands from `modules/01-llm-tool-calling`. Help and listing work
offline without AWS credentials. The runner validates the Pydantic schema
and unique IDs in [scenarios.json](evaluations/scenarios.json) before running
a selected scenario. Enter scenario IDs with `--scenario` in PowerShell.
Typing an ID at the interactive `You>` prompt sends the literal text to Bedrock.

```powershell
uv run --locked python -m nexora_tool_calling.evaluate
uv run --locked python -m nexora_tool_calling.evaluate --list
```

**Live evaluations consume AWS Bedrock tokens and may incur charges.**
Both setup prompts and evaluated prompts can trigger multiple invocations.
Use the same AWS configuration as the interactive agent. Choose one command
below. Only `--all` runs the entire dataset.

```powershell
uv run --locked python -m nexora_tool_calling.evaluate --scenario reset-reference
uv run --locked python -m nexora_tool_calling.evaluate --scenario single-status --output single.json
uv run --locked python -m nexora_tool_calling.evaluate --all --output native-baseline.json
```

### What gets evaluated

Each scenario gets a fresh agent and empty history. The runner processes
`conversation_setup` in order. A setup line of `/reset` clears history locally
without an invocation. For example, `reset-reference` looks up ROB-001,
resets the session, then asks "What was its vibration reading?" Only the
last question is scored. The lookup still contributes to setup costs.

The agent receives the setup prompts and final `user_prompt` through the
normal Converse loop. It never receives the answer key. The existing tool
callback records final-turn requests across all rounds, including requests
that return tool errors. Each `expected_tool_selection.any_of` alternative
is a complete list of calls. A match requires identical tool names and
arguments in any order, including repeated calls. Machine IDs are trimmed
and compared case-insensitively. An empty alternative accepts zero calls.
A mismatch prints expected and actual calls. A successful comparison only
establishes tool selection, even if one of those tools returned an error.

### Reading a baseline report

- `results` pairs each scenario and its review criteria with the actual
  response, calls, setup metrics and final-turn metrics. Review the answer
  against `expected_facts` and `behavioral_constraints` yourself. Both statuses
  remain `REQUIRES_REVIEW` regardless of the tool selection result.
- `summary.tool_selection_pass_rate` is the fraction of **all selected
  scenarios** with a tool match. A failed setup skips the final question.
  A failed execution retains any partial calls and measurements. Both count
  as agent failures and remain `NOT_EVALUATED` for tool selection.
- `summary.setup` and `summary.evaluated` separately sum end-to-end turn
  durations in milliseconds, invocations, tool requests, tool errors,
  failures and reported tokens. Compare token coverage counts with
  invocations to spot partial totals. Missing token totals appear as `null`.
- Exit code 0 means execution completed, including possible tool mismatches.
  Code 1 indicates at least one failed agent turn. Code 2 indicates a CLI,
  configuration, dataset or report error.
- `--output` writes UTF-8 JSON with the model configuration and UTC timestamp.
  Use an existing directory and a distinct filename for each run. Reports
  can contain model responses and raw tool arguments. Keep them private.
  Use the same scenarios and model settings when comparing architectures.
  Live responses can vary between runs.

## Architectural decisions and trade-offs

| Decision | Benefit | Cost |
| --- | --- | --- |
| Native Boto3 Converse | Request and response details remain visible for learning and debugging. | The agent handles protocol validation and message sequencing itself. |
| Explicit registry and Pydantic validation | Python limits execution and checks inputs independently of the model. | Tool definitions and handlers must stay aligned. |
| Sequential dispatch | Preserves request order and simplifies error correlation. | Tool durations add up within a batch. |
| Stage messages until success | A failed turn leaves the previous conversation usable. | History consumes memory and must be sent again on each call. |
| Standard-library JSON logging | Diagnostics work locally without another service. | Retention and cross-session analysis require separate tooling. |

## Known limitations

- Five static snapshots provide no live telemetry, maintenance history, alarm
  thresholds or machine controls. The assistant cannot establish root cause.
- The prompt asks for grounded answers. Python validates tool inputs and the
  response structure, but generated factual claims still require review.
- The ten-invocation limit bounds model calls. It provides no overall deadline
  or separate cap on the number of requests in a single tool batch.
- Session history is in memory and grows until reset or exit. Rolling back
  history cannot undo an external side effect. All current tools are read-only.
- The CLI displays tool inputs and outputs. Use fictional data and keep the
  interactive transcript separate from structured diagnostics.
- Offline tests cannot verify account access, live model compatibility,
  model quality, service latency or actual SDK retry behavior.

## Key concepts learned

A turn can span several Converse invocations. Each invocation can produce
several tool requests, and each request needs its own matching result.
A retry repeats an SDK attempt inside one invocation. A model correction
after a tool error starts a new invocation. Following the turn ID across
these events explains how a successful answer can include a failed lookup
and why end-to-end duration differs from the sum of service latencies.
