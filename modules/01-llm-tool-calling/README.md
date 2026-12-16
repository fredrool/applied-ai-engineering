# Module 01 — LLM & Tool Calling

[Explore the 10 phases and their learning objectives](PHASES.md)

## Objective

Phase 3 introduces an interactive manufacturing operations assistant using
Boto3's synchronous Bedrock Runtime `converse` method. The system prompt in
`prompts.py` asks the model to give concise, practical answers in the user's
language and acknowledge missing information. The assistant has no tools or
live machine data. Treat its answers as guidance, not verified equipment status.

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

Try entering these lines one at a time. The second question refers to the
first. After the reset, the assistant should acknowledge that it cannot
verify the machine's current status.

```text
What is predictive maintenance?
How could we apply it to a conveyor belt?
/reset
Is conveyor CV-102 running right now?
/exit
```

Empty lines are ignored. Use `/reset` to clear the local history while keeping
the system prompt. Use `/exit`, Ctrl+C, or end-of-input to close the session.

## How conversation history works

Each request sends the system prompt separately in `system` and the entire
ordered conversation in `messages`, including the latest user question.
The application appends the complete `output.message` to memory so all native
content blocks are available on the next turn. Only text blocks are printed.

After each answer the CLI shows input and output token counts from `usage`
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
