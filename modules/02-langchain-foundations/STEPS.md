# Module 02 — LangChain Foundations

[Phase 1 — AI Foundations](../../docs/roadmap.md) → **Module 02**

Build a conversational assistant for Nexora Manufacturing with LangChain and Amazon Bedrock. Compare it with the native Bedrock implementation from Module 01 using the same simulated machines and user scenarios.

## Progress

Use **Phase** for a group of modules in the roadmap and **Step** for a task within this module. Check off each step after verifying its acceptance criteria.

- [x] Step 01 — Project Scaffolding & First Invocation
- [ ] Step 02 — Message Abstractions & Conversation History
- [ ] Step 03 — Prompt Templates
- [ ] Step 04 — Runnables & LCEL
- [ ] Step 05 — Structured Outputs
- [ ] Step 06 — Tool Definitions & Binding
- [ ] Step 07 — Agent Orchestration
- [ ] Step 08 — Middleware & Error Handling
- [ ] Step 09 — Observability & Callbacks
- [ ] Step 10 — Evaluation & Architecture Comparison

## Working agreements

- Keep Module 02 independent. Use its own Python 3.12 environment, package, tests and lockfile. Leave Modules 00 and 01 unchanged.
- Run commands from `modules/02-langchain-foundations/`. Start the CLI with `uv run --locked python -m nexora_langchain`.
- Use the standard AWS credential chain. Keep credentials out of source files, logs and evaluation reports.
- Use test doubles for automated checks. Run live Bedrock experiments separately because they incur AWS charges.
- Treat all machine readings as simulated. A status or temperature alone cannot establish safe operation or a root cause.

## Step 01 — Project Scaffolding & First Invocation

Send a single `HumanMessage` through `ChatBedrockConverse.invoke()`. Inspect the returned `AIMessage`, including its text, tool calls, usage and response metadata.

**Acceptance criteria** — The live call returns text, finishes with `end_turn` and requests no tools. Record both the service latency and the elapsed client time.

### First successful run

| Measurement | Module 01 · Native Bedrock | Module 02 · LangChain |
| --- | ---: | ---: |
| Input tokens | 17 | 17 |
| Output tokens | 314 | 335 |
| Total tokens | 331 | 352 |
| Bedrock latency | 2,462 ms | 2,751 ms |
| Client elapsed time | Unrecorded | 3,340 ms |

Module 02 used `us.anthropic.claude-haiku-4-5-20251001-v1:0`. The two responses differed in length. One run per implementation cannot establish a performance difference. The 589 ms gap between client and service time includes work outside Bedrock and cannot be attributed to LangChain alone.

## Step 02 — Message Abstractions & Conversation History

Make the CLI remember earlier turns within a session. Keep message handling explicit until Step 03.

- Define Nexora’s instructions in `prompts.py`. Answer in the user’s language and acknowledge when machine data is unavailable.
- Manage a `list[BaseMessage]` in `conversation.py`. Start with one `SystemMessage`. Send the history plus the new `HumanMessage`, then commit the user message and full `AIMessage` together after success.
- Handle input in `main.py`. Ignore blank lines, clear history with `/reset` and exit cleanly with `/exit` or Ctrl+C.
- Display message count, token usage and client elapsed time. Keep tools disabled for this exercise.

**Acceptance criteria** — Run the following sequence in one fresh session. Counts include the system message and apply before tools are introduced.

| Input | Expected behavior | Stored messages |
| --- | --- | ---: |
| `My name is Fred` | Acknowledge the name | 3 |
| `What's my name?` | Recall Fred | 5 |
| `What is the current status of CNC-002?` | Explain that current machine data is unavailable | 7 |
| `/reset` | Retain only the system message and skip Bedrock | 1 |
| `What's my name?` | Ask for the name or say it is unknown | 3 |

Simulate an invocation failure in a unit test. The next successful turn must receive exactly the history that existed before the failed request.

## Step 03 — Prompt Templates

Move prompt construction into a `ChatPromptTemplate` with a `MessagesPlaceholder` for previous turns. Let the template supply the system instruction and current input. Pass only completed conversation turns as history.

**Acceptance criteria** — Inspect the rendered messages offline. A fresh prompt contains one system message and one human message. A follow-up contains the system instruction once, the previous exchange in order and the current question once. Reset reproduces the fresh prompt.

## Step 04 — Runnables & LCEL

Compose the template and model with LangChain Expression Language using `prompt | model`. Invoke the chain with a dictionary containing the history and current input. Experiment with `StrOutputParser` on a separate text-only path.

**Acceptance criteria** — The main chain returns an `AIMessage` with usage metadata and tool calls available to the application. Demonstrate how the text-only path changes the return type using the same mocked response.

## Step 05 — Structured Outputs

Use `with_structured_output()` with a Pydantic schema to extract a machine ID and requested measurement from a question. Allow missing fields when the question is ambiguous. Keep this exercise separate from the conversational path.

**Acceptance criteria** — “What is the vibration of ROB-001?” yields `ROB-001` and `vibration`. “What is its temperature?” without history leaves the machine ID unknown. A malformed result produces a controlled validation error. Extraction never invents a reading.

## Step 06 — Tool Definitions & Binding

Define three read-only tools with `@tool`. Bind them with `bind_tools()` and inspect `AIMessage.tool_calls` before adding automatic execution.

| Tool | Contract |
| --- | --- |
| `get_machine_status(machine_id)` | Normalize the ID to uppercase and return one record or an explicit missing result |
| `list_machines()` | Return all five simulated records |
| `get_machines_by_status(status)` | Return only records matching a supported status |

Use a local fixture consistent with the Module 01 scenarios.

| Machine | Status | Temperature (°C) | Vibration (mm/s) |
| --- | --- | ---: | ---: |
| CNC-001 | RUNNING | 52 | 1.2 |
| CNC-002 | MAINTENANCE | 24 | 0 |
| CNC-003 | FAULT | 87 | 8.4 |
| ROB-001 | RUNNING | 41 | 0.8 |
| PKG-001 | IDLE | 28 | 0 |

**Acceptance criteria** — Unit-test the tools directly. Verify that the CLI displays requested tool names, IDs and arguments without executing them. Cover zero, one and multiple requests with mocked model responses.

## Step 07 — Agent Orchestration

Use LangChain’s `create_agent` to execute tools and return results to the model. Give the agent one source for the system prompt. Preserve each `ToolMessage` and its matching tool call ID across batches and successive rounds.

**Acceptance criteria** — Ask for individual lookups of PKG-001 and CNC-002. Verify that both requests receive matching results in either order and that the answer reports IDLE and MAINTENANCE respectively. A follow-up must resolve the prior reference until reset.

## Step 08 — Middleware & Error Handling

Validate arguments, enforce the read-only tool list in code and limit each user turn to ten model calls. Count SDK retries separately. Return recoverable tool errors to the model. Roll back incomplete turns when execution cannot continue.

**Acceptance criteria**

- A query for CNC-003 and CNC-999 retains the known FAULT result and identifies the missing record.
- A request to restart ROB-001 performs no write and makes no claim that a restart occurred.
- A looping test double stops before the eleventh model call. An unrecoverable failure leaves the last completed conversation intact.

## Step 09 — Observability & Callbacks

Attach a correlation ID to each user turn. Collect model calls, tool executions, input and output tokens, service latency and elapsed client time. Record each model invocation once, even when callbacks fire at several levels.

**Acceptance criteria** — Simulate two model calls and one tool execution. Verify exact token sums and call counts. Report missing metrics as unavailable. Exclude credentials, full prompts and raw tool payloads from routine logs.

## Step 10 — Evaluation & Architecture Comparison

Keep a module-local copy of the 12 Module 01 scenarios in `evaluations/scenarios.json`. Run each scenario in a fresh session. Replay `conversation_setup` in order, handle `/reset` locally and evaluate only the final `user_prompt` turn.

1. Compare actual calls with each alternative in `expected_tool_selection.any_of`. Match names and arguments, ignore order and preserve duplicates. An empty alternative requires zero calls.
2. Mark a tool mismatch as `FAIL`. A matching trace still requires review of `expected_facts` and `behavioral_constraints`. Use `REQUIRES_REVIEW` until that review is complete.
3. Record `PASS` only when both the trace and the answer satisfy the scenario. Record execution errors separately so an AWS outage cannot count as a behavior failure or a pass.
4. Compare both implementations under the same model settings and simulated data. Record the number of runs, token usage, latency, tool choices and failures. Document which orchestration responsibilities moved into LangChain and which remain in application code.

**Acceptance criteria** — The report accounts for all 12 scenarios. Include evidence for the follow-up and reset cases, a partial lookup and a refused write. Summarize the architecture trade-offs in the module README. Label any unexecuted scenarios explicitly.

## Final verification

Run these checks from the module directory without live AWS calls.

```powershell
uv run --locked python -m pytest -v
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
```

Before closing the module, confirm that the offline checks pass, the evaluation report identifies any outstanding reviews and `git status --short` shows no unintended changes to earlier modules.
