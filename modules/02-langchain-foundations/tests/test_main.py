import runpy
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage


@pytest.mark.parametrize("structured", [False, True])
def test_module_invocation(structured: bool, capsys: pytest.CaptureFixture[str]) -> None:
    settings = {
        "AWS_REGION": " us-west-2 ",
        "BEDROCK_MODEL_ID": "test-model",
        "BEDROCK_MAX_TOKENS": "128",
    }
    answer = "Vibration trends can warn of bearing wear."
    response = AIMessage(
        content=[{"type": "text", "text": answer}] if structured else answer,
        response_metadata={"stopReason": "end_turn"},
        usage_metadata={"input_tokens": 12, "output_tokens": 9, "total_tokens": 21},
    )

    with (
        patch.dict("os.environ", settings, clear=True),
        patch("nexora_langchain.model.ChatBedrockConverse") as constructor,
        patch("nexora_langchain.main.perf_counter", side_effect=[10.0, 10.125]),
    ):
        constructor.return_value.invoke.return_value = response
        runpy.run_module("nexora_langchain", run_name="__main__")

    constructor.assert_called_once_with(model="test-model", region_name="us-west-2", max_tokens=128)
    constructor.return_value.invoke.assert_called_once_with(
        [HumanMessage(content="What is predictive maintenance in a manufacturing environment?")]
    )
    assert capsys.readouterr().out.splitlines() == [
        f"Response Python type: {AIMessage}",
        f"Generated text: {answer}",
        f"Raw response content: {response.content!r}",
        f"Response metadata: {response.response_metadata}",
        f"Usage metadata: {response.usage_metadata}",
        "Tool calls: []",
        "Client-side execution duration: 0.125 s",
    ]
