from unittest.mock import patch

import pytest
from pydantic import ValidationError

from nexora_langchain.config import load_config


def test_defaults() -> None:
    with patch.dict("os.environ", clear=True):
        config = load_config()

    assert config.region == "us-east-1"
    assert config.model_id == "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert config.max_tokens == 512


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("AWS_REGION", " "),
        ("BEDROCK_MODEL_ID", ""),
        ("BEDROCK_MAX_TOKENS", "0"),
        ("BEDROCK_MAX_TOKENS", "many"),
    ],
)
def test_invalid_settings(key: str, value: str) -> None:
    with patch.dict("os.environ", {key: value}, clear=True), pytest.raises(ValidationError):
        load_config()
