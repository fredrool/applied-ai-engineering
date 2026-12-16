from typing import Any

import boto3

from nexora_tool_calling.config import BedrockConfig


def converse(message: str, config: BedrockConfig) -> dict[str, Any]:
    client = boto3.client("bedrock-runtime", region_name=config.region)
    return client.converse(
        modelId=config.model_id,
        messages=[{"role": "user", "content": [{"text": message}]}],
        inferenceConfig={"maxTokens": config.max_tokens},
    )
