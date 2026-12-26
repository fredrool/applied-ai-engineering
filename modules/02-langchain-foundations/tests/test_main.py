import runpy
from collections.abc import Iterator
from unittest.mock import MagicMock, call, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from nexora_langchain.prompts import SYSTEM_PROMPT


@pytest.fixture
def invoke() -> MagicMock:
    return MagicMock()


@pytest.fixture(autouse=True)
def constructor(invoke: MagicMock) -> Iterator[MagicMock]:
    def fake_model(value: ChatPromptValue) -> AIMessage:
        return invoke(value.to_messages())

    settings = {
        "AWS_REGION": " us-west-2 ",
        "BEDROCK_MODEL_ID": "test-model",
        "BEDROCK_MAX_TOKENS": "128",
    }
    with (
        patch.dict("os.environ", settings, clear=True),
        patch("nexora_langchain.model.ChatBedrockConverse") as factory,
    ):
        factory.return_value = RunnableLambda(fake_model)
        yield factory


@pytest.mark.parametrize("terminal, expected", [(True, "\033[1;96mYou:\033[0m "), (False, "You: ")])
def test_input_prompt(invoke: MagicMock, terminal: bool, expected: str) -> None:
    with (
        patch("sys.stdout.isatty", return_value=terminal),
        patch("builtins.input", return_value="/exit") as read,
    ):
        runpy.run_module("nexora_langchain", run_name="__main__")

    read.assert_called_once_with(expected)
    invoke.assert_not_called()


def test_interactive_session(
    constructor: MagicMock, invoke: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    name = HumanMessage(content="My name is Fred")
    recall = HumanMessage(content="What's my name?")
    status = HumanMessage(content="What is the current status of CNC-002?")
    system = SystemMessage(content=SYSTEM_PROMPT)
    hello = AIMessage(
        content=[{"type": "text", "text": "Hello Fred."}],
        response_metadata={"stopReason": "end_turn"},
        usage_metadata={"input_tokens": 12, "output_tokens": 9, "total_tokens": 21},
    )
    remembered = AIMessage(content="Fred.")
    unknown = AIMessage(content="Current machine data is unavailable.")
    invoke.side_effect = [hello, remembered, unknown, AIMessage(content="What is your name?")]
    inputs = [
        "",
        "  ",
        name.content,
        recall.content,
        status.content,
        "/reset",
        recall.content,
        "/exit",
    ]
    with (
        patch("builtins.input", side_effect=inputs),
        patch.object(
            ChatPromptTemplate, "invoke", autospec=True, side_effect=ChatPromptTemplate.invoke
        ) as render,
        patch("nexora_langchain.main.perf_counter", side_effect=[10.0, 10.125] * 4),
    ):
        runpy.run_module("nexora_langchain", run_name="__main__")

    constructor.assert_called_once_with(model="test-model", region_name="us-west-2", max_tokens=128)
    assert [request.args[1] for request in render.call_args_list] == [
        {"history": [], "user_input": name.content},
        {"history": [name, hello], "user_input": recall.content},
        {"history": [name, hello, recall, remembered], "user_input": status.content},
        {"history": [], "user_input": recall.content},
    ]
    assert invoke.call_args_list == [
        call([system, name]),
        call([system, name, hello, recall]),
        call([system, name, hello, recall, remembered, status]),
        call([system, recall]),
    ]
    output = capsys.readouterr().out
    assert [line for line in output.splitlines() if "messages" in line] == [
        "History messages: 0 before, 2 after",
        "Prompt messages sent: 2",
        "History messages: 2 before, 4 after",
        "Prompt messages sent: 4",
        "History messages: 4 before, 6 after",
        "Prompt messages sent: 6",
        "Conversation reset. History messages: 0",
        "History messages: 0 before, 2 after",
        "Prompt messages sent: 2",
    ]
    assert "Nexora: Hello Fred." in output
    assert "Input tokens: 12\nOutput tokens: 9\nTotal tokens: 21" in output
    assert "Total tokens: unavailable" in output
    assert output.count("Client-side execution duration: 0.125 s") == 4
    assert "stopReason" not in output


def test_failed_turn_is_discarded(invoke: MagicMock, capsys: pytest.CaptureFixture[str]) -> None:
    answer = AIMessage(content="First answer")
    invoke.side_effect = [answer, RuntimeError("failure"), AIMessage(content="Recovered")]
    with patch("builtins.input", side_effect=["First", "Failed", "Retry", "/exit"]):
        runpy.run_module("nexora_langchain", run_name="__main__")

    assert invoke.call_count == 3
    assert invoke.call_args_list[2] == call(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content="First"),
            answer,
            HumanMessage(content="Retry"),
        ]
    )
    output = capsys.readouterr().out
    assert "History unchanged" in output
    assert "Nexora: Recovered" in output
    assert "History messages: 2 before, 4 after" in output
    assert output.count("Prompt messages sent: 4") == 1


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, EOFError])
def test_input_interrupted(invoke: MagicMock, interrupt: type[BaseException]) -> None:
    with patch("builtins.input", side_effect=["  ", interrupt]):
        runpy.run_module("nexora_langchain", run_name="__main__")
    invoke.assert_not_called()


def test_rapid_blank_input_stops_prompt_loop(
    invoke: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    with (
        patch("builtins.input", side_effect=[""] * 5) as read,
        patch("nexora_langchain.main.monotonic", return_value=1.0),
    ):
        runpy.run_module("nexora_langchain", run_name="__main__")

    assert read.call_count == 5
    assert "Repeated rapid blank input" in capsys.readouterr().out
    invoke.assert_not_called()


def test_ordinary_blank_lines_keep_session_open(invoke: MagicMock) -> None:
    with (
        patch("builtins.input", side_effect=[" "] * 6 + ["/exit"]) as read,
        patch("nexora_langchain.main.monotonic", side_effect=range(13)),
    ):
        runpy.run_module("nexora_langchain", run_name="__main__")

    assert read.call_count == 7
    invoke.assert_not_called()
