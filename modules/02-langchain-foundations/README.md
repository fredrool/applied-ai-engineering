# Module 02 - LangChain Foundations

## Step 07 - Agent orchestration

The Nexora Manufacturing assistant answers follow-up questions in the user's
language during one interactive session. Normal chat has no access to machine records
or live telemetry. The [system prompt](src/nexora_langchain/prompts.py) directs it
to acknowledge missing evidence and avoid unsupported health or safety claims.

### Run the agent

In the interactive CLI, prefix **each** agent question with `/agent`.
These examples use the local simulated dataset. Each agent turn can make
multiple billable Bedrock calls.

```text
/agent Look up PKG-001 and CNC-002 individually. Compare their statuses.
/agent Quelle est la température de la deuxième machine ?
/reset
/agent Quelle est la température de la deuxième machine ?
```

Expect IDLE for PKG-001 and MAINTENANCE for CNC-002. After reset, the last
question lacks a reference and should prompt a clarification. These are
examples for live evaluation. Offline tests script the model's choices.

| Input | Behavior | History |
| --- | --- | --- |
| Plain question | One chat invocation without tools | Chat only |
| `/agent <question>` | Automatically runs requested read-only tools and returns an answer | Agent only |
| `/tools <question>` | Shows requests without executing them | Stateless |
| `/extract <question>` | Extracts a typed machine query | Stateless |
| `/tools-schema` | Prints schemas locally | Stateless |
| `/reset` | Clears both histories locally | Both |

### What the graph does

[main.py](src/nexora_langchain/main.py) calls `create_agent` once with the
original unbound chat model, `MACHINE_TOOLS` and the agent system prompt.
It returns a compiled LangGraph graph. One call to `invoke()` can run the
model several times before returning a state dictionary containing `messages`.

```mermaid
flowchart LR
    H[History plus new question] --> M[Model]
    M -->|Tool requests| T[Execute registered tools]
    T -->|ToolMessages| M
    M -->|Final answer| S[Return state]
```

The model can request several tools together or ask for more after seeing
results. Each `ToolMessage.tool_call_id` matches the original request's
`id`, so callers can associate results with requests in any order.
Module 01 handled the Converse loop, dispatch and result formatting in Python.
Here LangChain and LangGraph handle those tasks. The application supplies the
tools, validates domain inputs, manages session history and displays the trace.

### History, trace and metrics

[agent.py](src/nexora_langchain/agent.py) passes a copy of the completed agent
history plus one new human message. The graph supplies the system prompt
on model calls. It stays outside stored history. On success the complete
returned message list replaces the old list, retaining intermediate requests,
tool results and the final reply. No checkpointer or persistent storage is used.

Only messages beyond the previous history length contribute to the trace.
Each new `AIMessage` counts as one model invocation. Its tool calls count as
requests, and each `ToolMessage` counts as one result. Two lookups in a single
batch followed by an answer therefore produce two invocations, two requests
and two results. Two successive lookup rounds usually take three invocations.

The CLI sums each token field from new AI messages. If any usage record is
missing, it reports how many are missing and marks the totals unavailable.
Input token usage includes context sent again on each call. Elapsed time
covers the whole graph invocation, including tool execution. The trace omits
intermediate model text, reasoning blocks and provider metadata.

The temporary recursion limit of 24 applies to graph steps. Tool processing
also uses steps, so this setting cannot enforce an exact model call budget.
A failed run leaves history unchanged. Without a returned state the CLI cannot
reconstruct the failed run's partial usage.

### Inspect tool definitions and selection

Run these commands at the CLI prompt. Only the first command is local.

```text
/tools-schema
/tools What is predictive maintenance?
/tools Quelle est la température de CNC-002 ?
/tools Which machines are in FAULT?
/tools Compare the vibration of ROB-001 and CNC-003.
```

`/tools-schema` prints each tool's Python type, name, description and generated
input JSON Schema. The `@tool` decorator wraps each typed function as a
`StructuredTool`. LangChain uses the function name and docstring to describe
the operation. Pydantic derives input fields from the signature, including
the ID pattern and allowed status values. No provider schema is maintained by hand.

| Tool | Direct invocation result in offline tests |
| --- | --- |
| `get_machine_status(machine_id)` | One record or an explicit `found: false` with the normalized ID |
| `list_machines()` | All five simulated records |
| `get_machines_by_status(status)` | Records matching RUNNING, MAINTENANCE, FAULT or IDLE |

[machines.py](src/nexora_langchain/machines.py) holds the frozen Pydantic records,
in-memory repository and service. It has no LangChain imports. The service
validates identifiers and statuses independently. The wrappers in
[tools.py](src/nexora_langchain/tools.py) return JSON-compatible data marked
`simulated: true`. The fields `temperature_c` and `vibration_mm_s` use °C and mm/s.

```python
model_with_tools = model.bind_tools(MACHINE_TOOLS)
inspection_chain = tool_prompt | model_with_tools
```

Binding returns a Runnable configured with the tool definitions. It leaves
tool selection automatic. Each nonempty `/tools` question makes one model
request without reading or changing chat history. The model can return text,
zero or more requests, or both. The adapter maps a Bedrock `toolUse` block
to an entry in `AIMessage.tool_calls` with `name`, `args` (from `input`),
`id` (from `toolUseId`) and `type` set to `tool_call`.

The CLI displays parsed requests and reports `invalid_tool_calls` separately.
Parsing a request does not validate its arguments against the business rules.
The `/tools` command stops after inspection. It never dispatches requests, returns records
to the model or sends a follow-up call. Direct tool tests exercise the local
service separately from model selection.

### Extract a machine query

Use `/extract <question>` in the interactive CLI for a single English or French
question. The command extracts what the user asked for without looking up a
machine or reporting a reading. An empty command prints usage locally.

```text
/extract Quelle est la température de cnc-002 ?
```

Expected output before the token counts and elapsed time

```text
Parsed type: MachineQuery
{
  "machine_id": "CNC-002",
  "measurement": "temperature"
}
```

The CLI builds three LCEL chains and one agent once per session using the same configured model.
Chat uses `prompt | model`. Extraction runs independently with just the question.

```python
structured_model = model.with_structured_output(MachineQuery, include_raw=True)
extraction_chain = extraction_prompt | structured_model
result = extraction_chain.invoke({"question": question})
```

The [Pydantic contract](src/nexora_langchain/schemas.py) supplies field descriptions,
the ID pattern and the allowed measurement values for JSON Schema generation.
At runtime Pydantic rejects extra fields and invalid values, uppercases valid IDs
and defaults omitted fields to `None`. A valid object with two nulls represents
unknown information. A missing parsed object is an extraction failure.

| Result field | Purpose |
| --- | --- |
| `raw` | Original LangChain `AIMessage`, including `usage_metadata`, `response_metadata` and tool calls |
| `parsed` | Validated `MachineQuery` when parsing succeeds |
| `parsing_error` | Captured parsing or validation exception when available |

The CLI reports failures and displays usage when the raw reply is available.
An invocation exception can occur before any reply arrives. Neither outcome
reads or updates chat history.

With the default Claude Haiku 4.5 profile, `langchain-aws` 1.10.4 sends
`MachineQuery` as a tool schema through Converse's `toolConfig`. The adapter
parses the returned arguments. No application tool runs. The adapter has a
separate native `method="json_schema"` path using `outputConfig`.

### Semantic checks for a future live run

These are expected interpretations. Offline tests check validation, routing and
the adapter's handling of simulated replies. Only a model evaluation can check
how often it selects the right values. For example, `ROB-002` passes the format
check even if the question names `ROB-001`. The schema cannot establish existence.

| Question | Expected machine ID | Expected measurement |
| --- | --- | --- |
| What is the vibration of ROB-001? | ROB-001 | vibration |
| What is its temperature? | null | temperature |
| Quel est l'état de CNC-001 et CNC-002 ? | null | status |
| Tell me about PKG-001. | PKG-001 | null |

### From native Converse to LangChain

Module 01 builds Boto3 dictionaries and passes system instructions separately.
Here, `ChatBedrockConverse` translates a single ordered list of messages into
a Converse request and converts the reply back into an assistant message.

| LangChain class | Purpose | Native Bedrock equivalent |
| --- | --- | --- |
| `BaseMessage` | Common type for the history list | Role-specific dictionaries in Module 01 |
| `SystemMessage` | Instructions at index zero | Separate `system` parameter |
| `HumanMessage` | One user question | Message with role `user` and content blocks |
| `AIMessage` | Full reply with content, usage and response metadata | Assistant message and fields from the Converse response |

### Normal chat history and rendered prompts

`Conversation` stores completed pairs of human and assistant messages in memory.
It starts empty. The reusable `ChatPromptTemplate` in [prompts.py](src/nexora_langchain/prompts.py)
defines the order of messages for each request.

1. The template supplies one `SystemMessage` with Nexora's instructions.
2. `MessagesPlaceholder("history")` inserts the previous messages in order,
   preserving their roles and metadata. An empty list adds no messages.
3. The human template fills `{user_input}` with the current question.

`prompt.format_messages(history=history, user_input=text)` renders a fresh
list locally. You can inspect that list without creating an AWS client.

### How the chain works

A LangChain `Runnable` is a component with a common execution interface.
For a single synchronous request, call `invoke(input)`. LangChain Expression
Language (LCEL) uses Python's `|` operator to connect compatible components.

```python
chain = prompt | model
response = chain.invoke({"history": history, "user_input": text})
```

The first line builds a `RunnableSequence`. The second line runs it, passing
each component's output directly to the next component.

| Component | Input in this application | Output |
| --- | --- | --- |
| `ChatPromptTemplate` | Dictionary with `history` (list of messages) and `user_input` (string) | `ChatPromptValue` containing the ordered messages |
| `ChatBedrockConverse` | `ChatPromptValue` | `AIMessage` |
| `StrOutputParser` (test only) | `AIMessage` | `str` |

The [parser test](tests/test_output_parser.py) passes the same mocked reply
to `StrOutputParser().invoke(message)` without a second model call. A string
is convenient for display, but it carries no usage counts, response metadata
or tool calls. The main chain ends at the model so the CLI can display
`response.text` and keep the complete message in history.

### How a turn works

1. `__main__.py` calls `main()`. The CLI loads Pydantic settings and creates
   one model using `model.py` and the standard AWS credential chain.
2. `run_chat()` builds the sequence once before the input loop. Only the
   history snapshot and question change on each call to `chain.invoke()`.
3. On success, `append_turn()` stores the question and complete `AIMessage`
   together. The CLI displays `response.text`. Keeping the full reply preserves
   structured content and metadata for inspection.
4. If the request fails, the CLI reports the error type and accepts another
   question. The next prompt uses the same completed history and the new input.

Deep copies protect stored messages and nested metadata from caller edits.
Copying and resending the full history takes more work as the session grows.
Longer sessions can increase input token usage and reach the model's context
limit. History lives in memory until reset or exit.

See [STEPS.md](STEPS.md) for the first invocation measurements and the
conversation exercise.

### Windows setup

From the repository root in PowerShell, use the existing system CPython 3.12
and uv. Check that `python --version` reports 3.12 before creating the environment.

```powershell
Set-Location modules/02-langchain-foundations
python --version
$env:UV_PYTHON_DOWNLOADS = "never"
python -m venv --without-pip .venv
uv sync --locked
```

Run the remaining commands from this module directory. uv installs the local
package from `src/` and the locked development dependencies into `.venv`.
Activation is optional.

### Offline validation

After setup, the tests need no network access or AWS credentials. CLI tests use
Runnable doubles. The adapter test injects mock AWS clients into the real
LangChain integration and checks the request and response parsing offline.

```powershell
uv run --locked python -m pytest -v
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
```

### Live execution

Each question goes to Bedrock and may incur AWS charges. Use an
AWS profile or other SDK credentials with permission to invoke the configured
model in the selected region. Leave tracing disabled.

| Optional environment variable | Default |
| --- | --- |
| `AWS_REGION` | `us-east-1` |
| `BEDROCK_MODEL_ID` | `us.anthropic.claude-haiku-4-5-20251001-v1:0` |
| `BEDROCK_MAX_TOKENS` | `512` |

Pydantic trims the region and model ID and rejects blank values. The output
token limit must be a positive integer. To override it for the current
PowerShell session, run `$env:BEDROCK_MAX_TOKENS = "256"`.

```powershell
uv run --locked python -m nexora_langchain
```

Enter a question and press Enter. Try this sequence in one session.

| Input | History before | Prompt sent | History after |
| --- | ---: | ---: | ---: |
| My name is Fred | 0 | 2 | 2 |
| What's my name? | 2 | 4 | 4 |
| What is the current status of CNC-002? | 4 | 6 | 6 |
| `/reset` | 6 | No request | 0 |
| What's my name? | 0 | 2 | 2 |

The CLI calculates the prompt count as `len(history) + 2` before each request.
This avoids rendering twice. The formula assumes the template adds exactly
one system message and one human message. Revisit it if the template changes.
The prompt and updated history have equal lengths for different reasons.
The prompt adds the system instructions and the current question to prior
history. A successful turn adds the question and reply to prior history.
After reset the template still supplies Nexora's instructions, but the name
is gone.

Blank lines, `/reset`, `/exit`, `/tools-schema` and empty commands skip Bedrock.
Nonempty `/extract`, `/tools` and `/agent` requests use Bedrock and may incur charges.
Use `/exit`, Ctrl+C or end-of-input to quit.
If five consecutive blank lines each arrive in under 100 ms, the CLI exits
with a diagnostic to prevent a runaway prompt loop.

Each reply shows input, output and total tokens for that invocation, or
`unavailable` when usage is missing. Client elapsed time covers `chain.invoke()`,
including prompt rendering, network and adapter work. Raw metadata stays off screen.
