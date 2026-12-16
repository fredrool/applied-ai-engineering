import os

from pydantic import BaseModel, ConfigDict, Field, PositiveInt


class BedrockConfig(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    region: str = Field(default="us-east-1", alias="AWS_REGION", min_length=1)
    model_id: str = Field(
        default="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        alias="BEDROCK_MODEL_ID",
        min_length=1,
    )
    max_tokens: PositiveInt = Field(default=512, alias="BEDROCK_MAX_TOKENS")


def load_config() -> BedrockConfig:
    return BedrockConfig.model_validate(os.environ)
