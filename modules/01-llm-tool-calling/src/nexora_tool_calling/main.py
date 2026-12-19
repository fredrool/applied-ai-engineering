import json
from typing import Any

from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectionError,
    CredentialRetrievalError,
    HTTPClientError,
    NoCredentialsError,
    PartialCredentialsError,
    ProfileNotFound,
)
from pydantic import ValidationError

from nexora_tool_calling.agent import Agent, TurnError
from nexora_tool_calling.bedrock_client import BedrockClient
from nexora_tool_calling.config import load_config
from nexora_tool_calling.observability import TurnMetrics, cli_logging


def aws_error_message(error: BotoCoreError | ClientError) -> str:
    if isinstance(error, ClientError):
        code = error.response.get("Error", {}).get("Code")
        if code in ("ThrottlingException", "TooManyRequestsException"):
            return "Bedrock throttled the request. Wait before trying again."
        if code in ("AccessDeniedException", "AccessDenied"):
            return "Bedrock access denied. Check model access and IAM permissions."
        if code in ("ExpiredTokenException", "ExpiredToken", "UnrecognizedClientException"):
            return "AWS credentials are invalid or expired. Refresh your session."
        if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0) >= 500:
            return "Bedrock is temporarily unavailable. Try again later."
        return "AWS rejected the request. Check the model, region, and request settings."
    if isinstance(
        error,
        (NoCredentialsError, PartialCredentialsError, CredentialRetrievalError, ProfileNotFound),
    ):
        return "Check your AWS profile and credentials, then refresh your session."
    if isinstance(error, (ConnectionError, HTTPClientError)):
        return "Could not reach Bedrock. Check your connection and try again later."
    return "AWS SDK error. Check your AWS configuration and session."


def display_tool(request: dict[str, Any], result: dict[str, Any]) -> None:
    print("Tool request")
    print(json.dumps(request, indent=2, ensure_ascii=False))
    print("Tool result")
    print(json.dumps(result, indent=2, ensure_ascii=False))


def display_metrics(metrics: TurnMetrics) -> None:
    def measured(key: str, unit: str = "") -> str:
        count = metrics.reported.get(key, 0)
        if not count:
            return "n/a"
        coverage = "" if count == metrics.invocations else f" ({count}/{metrics.invocations})"
        return f"{getattr(metrics, key)}{unit}{coverage}"

    reasons = ", ".join(reason or "n/a" for reason in metrics.stop_reasons)
    print(
        f"Turn {metrics.turn_id} | Total: {metrics.duration_ms:.2f} ms\n"
        f"Input tokens: {measured('input_tokens')} | Output tokens: {measured('output_tokens')} "
        f"| Latency: {measured('latency_ms', ' ms')} | Invocations: {metrics.invocations}\n"
        f"Cache read tokens: {measured('cache_read_tokens')} "
        f"| Cache write tokens: {measured('cache_write_tokens')}\n"
        f"Converse client: {metrics.client_ms:.2f} ms | SDK retries: {measured('sdk_retries')} "
        f"| Stops: {reasons or 'n/a'}\n"
        f"Tools: {metrics.tool_requests} | Errors: {metrics.tool_errors} "
        f"| Tool time: {metrics.tool_ms:.2f} ms"
    )


@cli_logging()
def main() -> None:
    print("Nexora Manufacturing | /reset to clear history | /exit to quit")
    try:
        config = load_config()
    except ValidationError as error:
        fields = ", ".join(str(item["loc"][0]) for item in error.errors(include_input=False))
        print(f"Startup failed: Check {fields}.")
        return
    try:
        agent = Agent(BedrockClient(config), on_tool=display_tool)
        while True:
            text = input("You> ").strip()
            if not text:
                continue
            if text == "/exit":
                break
            if text == "/reset":
                agent.conversation.reset()
                print("Conversation reset.")
                continue

            try:
                message = agent.run_turn(text)
            except TurnError as error:
                print(f"Turn failed: {error}")
            except (BotoCoreError, ClientError) as error:
                print(f"Turn failed: {aws_error_message(error)}")
            else:
                print("Nexora>")
                for block in message["content"]:
                    if "text" in block:
                        print(block["text"])
            finally:
                display_metrics(agent.metrics)
    except (BotoCoreError, ClientError) as error:
        print(f"Startup failed: {aws_error_message(error)}")
    except (KeyboardInterrupt, EOFError):
        print()
    print("Goodbye.")


if __name__ == "__main__":
    main()
