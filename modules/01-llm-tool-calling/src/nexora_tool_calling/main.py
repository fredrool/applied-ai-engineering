import json

from nexora_tool_calling.bedrock_client import BedrockClient
from nexora_tool_calling.config import load_config
from nexora_tool_calling.conversation import Conversation
from nexora_tool_calling.prompts import SYSTEM_PROMPT
from nexora_tool_calling.tools.definitions import TOOL_CONFIG


def main() -> None:
    conversation = Conversation()
    print("Nexora Manufacturing | /reset to clear history | /exit to quit")
    try:
        client = BedrockClient(load_config())
        while True:
            text = input("You> ").strip()
            if not text:
                continue
            if text == "/exit":
                break
            if text == "/reset":
                conversation.reset()
                print("Conversation reset.")
                continue

            conversation.add_user_message(text)
            response = client.converse(conversation.messages, SYSTEM_PROMPT, TOOL_CONFIG)
            message = response["output"]["message"]
            tool_requested = response["stopReason"] == "tool_use"
            if tool_requested:
                conversation.discard_pending_user_message()
            else:
                conversation.add_assistant_message(message)

            print("Nexora>")
            for block in message["content"]:
                if "text" in block:
                    print(block["text"])
                elif tool_requested and "toolUse" in block:
                    print("Tool request (not executed)")
                    print(json.dumps(block["toolUse"], indent=2, ensure_ascii=False))

            usage = response["usage"]
            print(
                f"Input tokens: {usage['inputTokens']} | Output tokens: {usage['outputTokens']} "
                f"| Latency: {response['metrics']['latencyMs']} ms"
            )
    except (KeyboardInterrupt, EOFError):
        print()
    print("Goodbye.")


if __name__ == "__main__":
    main()
