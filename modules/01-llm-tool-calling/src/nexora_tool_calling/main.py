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

from nexora_tool_calling.agent import Agent, TurnError
from nexora_tool_calling.bedrock_client import BedrockClient
from nexora_tool_calling.config import load_config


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


def main() -> None:
    print("Nexora Manufacturing | /reset to clear history | /exit to quit")
    try:
        agent = Agent(BedrockClient(load_config()), on_tool=display_tool)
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

            metrics = agent.metrics
            print(
                f"Input tokens: {metrics.input_tokens} | Output tokens: {metrics.output_tokens} "
                f"| Latency: {metrics.latency_ms} ms | Invocations: {metrics.invocations}"
            )
    except (BotoCoreError, ClientError) as error:
        print(f"Startup failed: {aws_error_message(error)}")
    except (KeyboardInterrupt, EOFError):
        print()
    print("Goodbye.")


if __name__ == "__main__":
    main()
