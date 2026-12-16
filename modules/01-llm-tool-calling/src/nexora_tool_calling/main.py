import json
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

from nexora_tool_calling.agent import Agent, TurnError
from nexora_tool_calling.bedrock_client import BedrockClient
from nexora_tool_calling.config import load_config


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
            except (TurnError, BotoCoreError, ClientError) as error:
                print(f"Turn failed: {error}")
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
    except (KeyboardInterrupt, EOFError):
        print()
    print("Goodbye.")


if __name__ == "__main__":
    main()
