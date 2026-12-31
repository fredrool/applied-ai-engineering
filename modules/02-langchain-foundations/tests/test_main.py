import json
import runpy
from collections.abc import Iterator
from unittest.mock import MagicMock, PropertyMock, call, patch

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    InvalidToolCall,
    SystemMessage,
    ToolCall,
)
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from nexora_langchain.prompts import SYSTEM_PROMPT
from nexora_langchain.schemas import MachineQuery
from nexora_langchain.tools import MACHINE_TOOLS, input_schema


@pytest.fixture
def invoke() -> MagicMock:
    return MagicMock()


@pytest.fixture
def extract() -> MagicMock:
    return MagicMock()


@pytest.fixture
def inspect_model() -> MagicMock:
    return MagicMock()


@pytest.fixture(autouse=True)
def constructor(
    invoke: MagicMock, extract: MagicMock, inspect_model: MagicMock
) -> Iterator[MagicMock]:
    def fake_model(value: ChatPromptValue) -> AIMessage:
        return invoke(value.to_messages())

    def fake_extraction(value: ChatPromptValue) -> dict:
        return extract(value.to_messages())

    def fake_inspection(value: ChatPromptValue) -> AIMessage:
        return inspect_model(value.to_messages())

    settings = {
        "AWS_REGION": " us-west-2 ",
        "BEDROCK_MODEL_ID": "test-model",
        "BEDROCK_MAX_TOKENS": "128",
    }
    with (
        patch.dict("os.environ", settings, clear=True),
        patch("nexora_langchain.model.ChatBedrockConverse") as factory,
    ):
        model = RunnableLambda(fake_model)
        factory.return_value = model
        with (
            patch.object(
                model,
                "with_structured_output",
                create=True,
                return_value=RunnableLambda(fake_extraction),
            ) as bind,
            patch.object(
                model, "bind_tools", create=True, return_value=RunnableLambda(fake_inspection)
            ) as bind_tools,
        ):
            yield factory
            bind.assert_called_once_with(MachineQuery, include_raw=True)
            bind_tools.assert_called_once_with(MACHINE_TOOLS)


@pytest.mark.parametrize("count", [0, 1, 2])
def test_tool_inspection(
    count: int,
    invoke: MagicMock,
    extract: MagicMock,
    inspect_model: MagicMock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls = [
        ToolCall(
            name="get_machine_status",
            args={"machine_id": machine_id},
            id=f"id-{index}",
            type="tool_call",
        )
        for index, machine_id in enumerate(["CNC-001", "ROB-001"][:count])
    ]
    reply = AIMessage(
        content="Réponse" if count != 2 else "",
        tool_calls=calls,
        usage_metadata={"input_tokens": 40, "output_tokens": 7, "total_tokens": 47},
    )
    inspect_model.return_value = reply
    question = "Quels sont les états ?"
    with (
        patch("builtins.input", side_effect=[f"/tools {question}", "/exit"]),
        patch("nexora_langchain.main.perf_counter", side_effect=[1, 1.25]),
        patch("nexora_langchain.main.Conversation.messages", new_callable=PropertyMock) as history,
        patch("nexora_langchain.main.Conversation.append_turn") as append,
        patch.object(BaseTool, "run") as execute,
        patch("nexora_langchain.tools.service") as service,
    ):
        runpy.run_module("nexora_langchain", run_name="__main__")
    inspect_model.assert_called_once()
    system, human = inspect_model.call_args.args[0]
    assert isinstance(system, SystemMessage)
    assert human == HumanMessage(content=question)
    history.assert_not_called()
    append.assert_not_called()
    execute.assert_not_called()
    assert not service.mock_calls
    invoke.assert_not_called()
    extract.assert_not_called()
    output = capsys.readouterr().out
    if reply.text:
        assert f"Nexora: {reply.text}" in output
    assert f"Requested tools: {count}" in output
    for request in calls:
        assert json.dumps(request, indent=2) in output
    assert "Tools were NOT executed" in output
    assert "Input tokens: 40\nOutput tokens: 7\nTotal tokens: 47" in output
    assert "Client-side execution duration: 0.250 s" in output


def test_invalid_calls_and_recovery(
    inspect_model: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    invalid = InvalidToolCall(
        name="list_machines", args="{", id="bad", error="Invalid JSON", type="invalid_tool_call"
    )
    inspect_model.side_effect = [
        RuntimeError("offline"),
        AIMessage(content="", invalid_tool_calls=[invalid]),
    ]
    with patch("builtins.input", side_effect=["/tools first", "/tools retry", "/exit"]):
        runpy.run_module("nexora_langchain", run_name="__main__")
    output = capsys.readouterr().out
    assert "Tool inspection failed" in output
    assert "Requested tools: 0" in output
    assert "Invalid tool calls: 1" in output
    payload = output.split("Invalid tool calls: 1\n")[1].split("\nInspection only.")[0]
    assert json.loads(payload) == invalid


def test_local_tool_commands(
    invoke: MagicMock,
    extract: MagicMock,
    inspect_model: MagicMock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with patch("builtins.input", side_effect=["/tools  ", "/tools-schema", "/exit"]):
        runpy.run_module("nexora_langchain", run_name="__main__")
    output = capsys.readouterr().out
    assert "Usage: /tools <question>" in output
    for item in MACHINE_TOOLS:
        assert str(type(item)) in output
        assert item.name in output
        assert item.description in output
        assert json.dumps(input_schema(item), indent=2) in output
    invoke.assert_not_called()
    extract.assert_not_called()
    inspect_model.assert_not_called()


def test_extraction_between_chat_turns(
    invoke: MagicMock, extract: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    first = AIMessage(content="Hello Fred.")
    invoke.side_effect = [first, AIMessage(content="Fred.")]
    question = "Quelle est la vibration de rob-001 ?"
    query = MachineQuery(machine_id="ROB-001", measurement="vibration")
    raw = AIMessage(
        content="", usage_metadata={"input_tokens": 30, "output_tokens": 5, "total_tokens": 35}
    )
    extract.return_value = {"raw": raw, "parsed": query, "parsing_error": None}
    inputs = ["I'm Fred", f"/extract {question}", "My name?", "/exit"]
    with (
        patch("builtins.input", side_effect=inputs),
        patch("nexora_langchain.main.perf_counter", side_effect=[1, 2, 3, 3.25, 4, 5]),
    ):
        runpy.run_module("nexora_langchain", run_name="__main__")

    extract.assert_called_once()
    system, human = extract.call_args.args[0]
    assert isinstance(system, SystemMessage)
    assert human == HumanMessage(content=question)
    assert invoke.call_count == 2
    assert invoke.call_args.args[0] == [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content="I'm Fred"),
        first,
        HumanMessage(content="My name?"),
    ]
    output = capsys.readouterr().out
    assert f"Parsed type: MachineQuery\n{query.model_dump_json(indent=2)}" in output
    assert "Input tokens: 30\nOutput tokens: 5\nTotal tokens: 35" in output
    assert "Client-side execution duration: 0.250 s" in output


def test_extraction_errors_and_empty_input(
    invoke: MagicMock, extract: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValidationError) as invalid:
        MachineQuery(machine_id="bad")
    extract.side_effect = [
        {"parsed": None, "parsing_error": invalid.value},
        {"parsed": None, "parsing_error": ValueError("bad output")},
        {"parsed": None, "parsing_error": None},
        RuntimeError("offline"),
        {"parsed": MachineQuery(), "parsing_error": None},
    ]
    inputs = ["/extract  ", *(["/extract What is its temperature?"] * 5), "/exit"]
    with (
        patch("builtins.input", side_effect=inputs),
        patch("nexora_langchain.main.Conversation.messages", new_callable=PropertyMock) as history,
        patch("nexora_langchain.main.Conversation.append_turn") as append,
    ):
        runpy.run_module("nexora_langchain", run_name="__main__")

    invoke.assert_not_called()
    assert extract.call_count == 5
    history.assert_not_called()
    append.assert_not_called()
    output = capsys.readouterr().out
    assert "Usage: /extract <question>" in output
    assert "failed validation" in output
    assert "Could not parse extraction" in output
    assert "Missing parsed MachineQuery" in output
    assert "Extraction request failed (RuntimeError)" in output
    assert output.count("Parsed type: MachineQuery") == 1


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
