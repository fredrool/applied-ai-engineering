from typing import Any

import boto3

from nexora_tool_calling.config import BedrockConfig
from nexora_tool_calling.conversation import Message


class BedrockClient:
    def __init__(self, config: BedrockConfig) -> None:
        self.config = config
        self.client = boto3.client("bedrock-runtime", region_name=config.region)

    def converse(self, messages: list[Message], system_prompt: str) -> dict[str, Any]:
        return self.client.converse(
            modelId=self.config.model_id,
            system=[{"text": system_prompt}],
            messages=messages,
            inferenceConfig={"maxTokens": self.config.max_tokens},
        )
