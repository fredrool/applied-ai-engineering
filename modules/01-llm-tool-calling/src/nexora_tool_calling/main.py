from nexora_tool_calling.bedrock_client import BedrockClient
from nexora_tool_calling.config import load_config
from nexora_tool_calling.conversation import Conversation
from nexora_tool_calling.prompts import SYSTEM_PROMPT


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
            response = client.converse(conversation.messages, SYSTEM_PROMPT)
            message = response["output"]["message"]
            conversation.add_assistant_message(message)

            print("Nexora>")
            for block in message["content"]:
                if "text" in block:
                    print(block["text"])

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
