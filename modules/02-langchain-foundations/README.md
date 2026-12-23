# Module 02 - LangChain Foundations

## Step 02 - Message abstractions and conversation history

The Nexora Manufacturing assistant answers follow-up questions in the user's
language during one interactive session. It has no access to machine records
or live telemetry. The [system prompt](src/nexora_langchain/prompts.py) directs it
to acknowledge missing evidence and avoid unsupported health or safety claims.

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

### How a turn works

1. `__main__.py` calls `main()`. The CLI loads Pydantic settings and creates
   one model using `model.py` and the standard AWS credential chain.
2. `Conversation` starts with one system message. The CLI adds the new
   `HumanMessage` to a snapshot and calls `model.invoke(messages)` synchronously.
3. On success, `append_turn()` stores the question and complete `AIMessage`
   together. The CLI displays `response.text`. Keeping the full reply preserves
   structured content and metadata for inspection.
4. If the request fails, the CLI reports the error type and accepts another
   question. The next request includes only previously completed turns and
   the new question.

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

After setup, the tests need no network access or AWS credentials. They replace
the model constructor before any AWS client is created and supply real
`AIMessage` objects as mock replies. A fixed clock makes the duration repeatable.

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

| Input | What to observe | Stored messages |
| --- | --- | ---: |
| My name is Fred | The assistant receives the name. | 3 |
| What's my name? | The previous exchange supplies the name. | 5 |
| What is the current status of CNC-002? | The assistant should acknowledge missing data. | 7 |
| `/reset` | Only the original system prompt remains. | 1 |
| What's my name? | The earlier name is absent from the request. | 3 |

Blank lines and commands skip Bedrock. Use `/exit`, Ctrl+C or end-of-input to quit.
If five consecutive blank lines each arrive in under 100 ms, the CLI exits
with a diagnostic to prevent a runaway prompt loop.

Each reply shows input, output and total tokens for that invocation, or
`unavailable` when usage is missing. Client elapsed time covers `invoke()`,
including network and adapter work. The message count includes the system
prompt and both sides of every completed turn. Raw metadata stays off screen.
