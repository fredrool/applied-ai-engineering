from langchain_aws import ChatBedrockConverse

from nexora_langchain.config import BedrockConfig


def create_model(config: BedrockConfig) -> ChatBedrockConverse:
    return ChatBedrockConverse(
        model=config.model_id,
        region_name=config.region,
        max_tokens=config.max_tokens,
    )
