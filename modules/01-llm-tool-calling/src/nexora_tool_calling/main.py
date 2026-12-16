import json

from nexora_tool_calling.bedrock_client import converse
from nexora_tool_calling.config import load_config


def main() -> None:
    response = converse(
        "What is predictive maintenance in a manufacturing environment?",
        load_config(),
    )
    content = response["output"]["message"]["content"]
    print("\n".join(block["text"] for block in content if "text" in block))
    print("\nRaw Bedrock response")
    print(json.dumps(response, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
