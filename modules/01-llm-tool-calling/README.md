# Module 01 — LLM & Tool Calling

## Objective

Phase 2 sends one synchronous user message through Boto3's Amazon Bedrock
Runtime `converse` method.

> What is predictive maintenance in a manufacturing environment?

The application prints the generated text followed by the full Boto3 response
as formatted JSON. Compare `output.message.content` with the printed answer,
then inspect `usage` and `stopReason`. The response includes request metadata,
so review it before sharing logs.

Machine status queries are planned for a later phase. This invocation uses
no system prompt, conversation history, or tools.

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

This command makes a live Bedrock request and may incur AWS charges.

```powershell
uv run --locked 01-llm-tool-calling
```

## Code quality and tests

The tests mock Boto3 client creation and require no AWS credentials or network
access to Bedrock.

```powershell
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
uv run --locked pytest -v
```
