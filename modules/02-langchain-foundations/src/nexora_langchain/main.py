from time import perf_counter

from langchain_core.messages import HumanMessage

from nexora_langchain.config import load_config
from nexora_langchain.model import create_model


def main() -> None:
    model = create_model(load_config())
    message = HumanMessage(content="What is predictive maintenance in a manufacturing environment?")

    start = perf_counter()
    response = model.invoke([message])
    duration = perf_counter() - start

    print(f"Response Python type: {type(response)}")
    print(f"Generated text: {response.text}")
    print(f"Raw response content: {response.content!r}")
    print(f"Response metadata: {response.response_metadata}")
    print(f"Usage metadata: {response.usage_metadata}")
    print(f"Tool calls: {response.tool_calls}")
    print(f"Client-side execution duration: {duration:.3f} s")
