# Module 02 - LangChain Foundations

## Phase 1 - One synchronous Bedrock invocation

Nexora Manufacturing asks one question per run.

> What is predictive maintenance in a manufacturing environment?

### Learning objectives

- Follow a `HumanMessage` through `invoke()` to an `AIMessage`.
- Compare the generated text with the message's underlying content and metadata.
- Identify which parts of Module 01's native Converse call LangChain handles.

### Architecture

`__main__.py` calls `main()`, which loads validated settings from `config.py`
and passes them to `create_model()` in `model.py`. The factory constructs
`ChatBedrockConverse` from `langchain_aws`. The AWS SDK resolves credentials
through its standard provider chain.

Module 01 builds the Boto3 Converse request and reads the provider's response
dictionary directly. Here the adapter translates LangChain messages to and
from Converse. This reduces provider-specific parsing, while adding a
translation step between the application and the AWS response.

`main.py` passes a one-item list to `invoke()` and waits for the reply.
The CLI prints the Python type and six details about the exchange.

| Output | What to look for |
| --- | --- |
| Generated text | `response.text` extracts readable text from the message. |
| Raw response content | `response.content` can be a string or a list of blocks. This is LangChain's representation after conversion from AWS. |
| Response metadata | Provider details such as the stop reason and service metrics, when available. |
| Usage metadata | Normalized token counts when the provider reports them. |
| Tool calls | Expect an empty list because no tools are bound. |
| Client-side execution duration | `perf_counter()` measures elapsed seconds around `invoke()`, including network and adapter work. Setup and printing are excluded. |

Each run starts fresh. Phase 1 uses no conversation history, prompt templates,
tools or agents. The application does not enable LangSmith tracing.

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

This command sends the question to Bedrock and may incur AWS charges. Use an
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
