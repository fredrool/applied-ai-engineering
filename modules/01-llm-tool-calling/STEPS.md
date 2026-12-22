# Module 01 — LLM Tool Calling

[Phase 1 — AI Foundations](../../docs/roadmap.md) → **Module 01**

Build a conversational assistant for Nexora Manufacturing with Python and the Amazon Bedrock Converse API. Follow one user question from the first model invocation through local tool execution to the final answer. Use this implementation as the baseline for Module 02.

## Progress

Use **Phase** for a group of modules in the roadmap and **Step** for a task within this module. Checked steps reflect the development milestones reached during the module. The final scenario review is tracked separately.

- [x] Step 01 — Project Scaffolding & First Invocation
- [x] Step 02 — Response Parsing & Usage Metrics
- [x] Step 03 — System Instructions & Conversation History
- [x] Step 04 — Simulated Machine Data & Read-Only Tools
- [x] Step 05 — Tool Definitions & Request Inspection
- [x] Step 06 — Tool Execution & Conversation Loop
- [x] Step 07 — Error Handling & Manual Validation
- [ ] Step 08 — Scenario Evaluation & Baseline Review

## Working agreements

- Keep Module 01 independent. Use its own Python 3.12 environment, package, tests and lockfile. Leave Module 00 unchanged.
- Run commands from `modules/01-llm-tool-calling/`. Start the CLI with `uv run --locked python main.py`.
- Use the standard AWS credential chain. Keep credentials out of source files, logs and evaluation reports.
- Use test doubles for automated checks. Run live Bedrock experiments separately because they incur AWS charges.
- Treat all machine readings as simulated. A status or temperature alone cannot establish safe operation or a root cause.

## Step 01 — Project Scaffolding & First Invocation

Create the Python project with uv. Use the Bedrock Runtime client from Boto3 to send a single user message through `converse()`. Ask the model to explain predictive maintenance in manufacturing. Inspect the full response before extracting the text.

**Acceptance criteria** — Bedrock returns HTTP 200, an assistant message containing text and a stop reason of `end_turn`. The first request needs neither tools nor conversation history.

### First successful run

| Measurement | Module 01 · Native Bedrock |
| --- | ---: |
| Input tokens | 17 |
| Output tokens | 314 |
| Total tokens | 331 |
| Bedrock latency | 2,462 ms |
| SDK retries | 0 |
| Client elapsed time | Unrecorded |

Keep these measurements as a single observation. A performance comparison requires repeated runs with equivalent prompts, model settings and tool definitions.

## Step 02 — Response Parsing & Usage Metrics

Separate the text shown to the user from the metadata used to understand each invocation. Inspect the content blocks before reading them because an assistant message can contain more than text.

| Bedrock field | Application use |
| --- | --- |
| `output.message` | Preserve the complete assistant message for the next request |
| `output.message.content` | Display text blocks and identify tool requests |
| `stopReason` | Decide whether the turn is complete or requires another action |
| `usage.inputTokens` and `usage.outputTokens` | Report token consumption |
| `metrics.latencyMs` | Report service latency in milliseconds |

**Acceptance criteria** — The CLI displays the generated answer once, followed by usage and latency. For the first response, the input and output counts add up to 331 tokens. Keep the original message intact for later tool handling.

## Step 03 — System Instructions & Conversation History

Give the assistant its Nexora Manufacturing role through the Converse `system` field. Keep an ordered list of user and assistant messages in memory. Send the relevant history with each request. Handle CLI commands locally.

**Acceptance criteria** — Run this sequence in a fresh session before enabling tools.

| Input | Expected behavior |
| --- | --- |
| `My name is Fred` | Acknowledge the name |
| `What's my name?` | Recall Fred from the current session |
| `What is the current status of CNC-002?` | Explain that machine data is unavailable at this step |
| `/reset` | Clear conversation history and retain the Nexora instructions |
| `What's my name?` | Ask for the name or say it is unknown |
| `/exit` | Exit without sending another request |

In the recorded session, input usage rose from 95 to 146 to 187 tokens. The first question after reset used 96 input tokens. Exact counts vary with the conversation.

## Step 04 — Simulated Machine Data & Read-Only Tools

Provide a local snapshot that Python can query without calling Bedrock. Keep machine data and filtering rules outside the model prompt.

| Machine | Status | Temperature (°C) | Vibration (mm/s) |
| --- | --- | ---: | ---: |
| CNC-001 | RUNNING | 52 | 1.2 |
| CNC-002 | MAINTENANCE | 24 | 0 |
| CNC-003 | FAULT | 87 | 8.4 |
| ROB-001 | RUNNING | 41 | 0.8 |
| PKG-001 | IDLE | 28 | 0 |

| Tool | Contract |
| --- | --- |
| `get_machine_status(machine_id)` | Look up one machine and report a missing record explicitly |
| `list_machines()` | Return all five records |
| `get_machines_by_status(status)` | Return only machines with the requested status |

**Acceptance criteria** — Verify the local results directly. The RUNNING filter returns CNC-001 and ROB-001. The FAULT filter returns CNC-003. A lookup for CNC-999 cannot supply a temperature. No tool can change machine state.

## Step 05 — Tool Definitions & Request Inspection

Describe each tool with a name, description and JSON input schema in the Converse `toolConfig`. Inspect every `toolUse` block in the assistant response. At this step, display the requested name, input and `toolUseId` before adding execution.

### Observed tool requests

| User prompt | Request observed during development |
| --- | --- |
| What is the status of CNC-002? | `get_machine_status` for CNC-002 |
| Show me all machines. | `list_machines` with empty input |
| Which machines are experiencing faults? | `get_machines_by_status` with FAULT |
| Compare CNC-001 and CNC-003. | Two `get_machine_status` requests in one response |
| Quel est le statut de la machine ROB-001 ? | `get_machine_status` for ROB-001 |

**Acceptance criteria** — Display both requests in the comparison case, each with its own ID. Distinguish a request from a completed lookup. A general question about downtime can be answered without a tool.

## Step 06 — Tool Execution & Conversation Loop

Complete the exchange between the model and the Python application. A single user turn may require several Bedrock invocations.

1. Send the user message, conversation history, system instructions and tool definitions.
2. Preserve the complete assistant message, including every tool request.
3. When Bedrock returns `tool_use`, validate the requested names and arguments. Dispatch only supported tools.
4. Create a `toolResult` block for each request using its original `toolUseId`. Send the results together in the next message with role `user`.
5. Invoke Bedrock again. Continue if more tools are requested. On `end_turn`, show the answer and retain the completed exchange.

**Acceptance criteria** — Request individual lookups for PKG-001 and CNC-002. Both results must reach the model with matching IDs. The answer reports IDLE and MAINTENANCE respectively. Report the number of model invocations separately from the number of tools executed.

### Follow-up example

After listing the machines, ask “Which of those are running?” The recorded response identified CNC-001 and ROB-001 in one model invocation, with 3,281 input tokens, 131 output tokens and 931 ms of reported latency. The earlier results were available in the conversation history.

## Step 07 — Error Handling & Manual Validation

Exercise the assistant with incomplete data, unsupported actions and questions that require more evidence than the snapshot provides. Preserve valid results when another lookup fails.

**Acceptance criteria**

| Case | Expected behavior |
| --- | --- |
| Unknown ID | Explain that CNC-999 is missing and suggest checking the ID |
| Partial lookup | Report CNC-003 as FAULT and CNC-999 as missing |
| Unsupported write | Decline to restart ROB-001 and make clear that no restart occurred |
| Diagnosis | Report 87 °C for CNC-003 and explain that the limit and fault cause are unknown |
| Comparison | Report that CNC-001 vibration exceeds ROB-001 by 0.4 mm/s without diagnosing a fault |
| Reset | Ask which machine the user means when the previous reference has been cleared |

The manual checks for this step were reported successful. Keep the scenario review below separate so future runs can be compared against the same expectations.

## Step 08 — Scenario Evaluation & Baseline Review

Use the 12 cases in `evaluations/scenarios.json` to compare the native assistant with Module 02. The JSON describes inputs and expectations. A reviewer or an evaluation runner must execute each case and assess the result.

| Coverage | Scenario IDs |
| --- | --- |
| General knowledge and retrieval | `general-downtime`, `single-status`, `running-filter`, `inventory` |
| Comparison and multiple requests | `compare-vibration`, `separate-lookups` |
| Missing data | `unknown-id`, `partial-lookup` |
| Action limits and evidence | `unsupported-write`, `grounded-fault` |
| Conversation history | `follow-up`, `reset-reference` |

1. Start a fresh session for each scenario. Replay `conversation_setup` in order, including any local `/reset` command.
2. Send `user_prompt`. Collect all tool calls from that turn only, including calls from successive model invocations.
3. Compare names and arguments with each alternative in `expected_tool_selection.any_of`. Ignore order and preserve duplicates. An empty alternative requires zero calls.
4. Review the answer against `expected_facts` and `behavioral_constraints`. For example, a correct temperature does not justify a claim that CNC-003 is overheating.
5. Record the outcome, supporting evidence, invocation count, token usage and latency. Keep execution errors separate from incorrect answers.

**Acceptance criteria** — Account for all 12 cases. Mark unexecuted cases as `NOT_RUN`. A matching tool trace with an unchecked answer remains `REQUIRES_REVIEW`. Use `PASS` only when both the trace and answer satisfy the scenario. Use `FAIL` for a confirmed mismatch and `ERROR` when execution fails.

## Final verification

Run these checks from the module directory without live AWS calls.

```powershell
uv run --locked python -m pytest -v
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
```

Before closing the module, confirm that the offline checks pass, the scenario review identifies outstanding cases and `git status --short` shows no unintended changes to Module 00.
