from typing import Any

import boto3
from botocore.config import Config

from nexora_tool_calling.config import BedrockConfig
from nexora_tool_calling.conversation import Message


class BedrockClient:
    def __init__(self, config: BedrockConfig) -> None:
        self.config = config
        self.client = boto3.client(
            "bedrock-runtime",
            region_name=config.region,
            config=Config(
                retries={"mode": "standard", "total_max_attempts": 3},
                connect_timeout=5,
                read_timeout=60,
            ),
        )

    def converse(
        self,
        messages: list[Message],
        system_prompt: str,
        tool_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "modelId": self.config.model_id,
            "system": [{"text": system_prompt}],
            "messages": messages,
            "inferenceConfig": {"maxTokens": self.config.max_tokens},
        }
        if tool_config is not None:
            request["toolConfig"] = tool_config
        return self.client.converse(**request)
