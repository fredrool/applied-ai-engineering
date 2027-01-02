import json
import sys
from time import monotonic, perf_counter

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import Runnable
from pydantic import ValidationError

from nexora_langchain.agent import run_agent
from nexora_langchain.config import load_config
from nexora_langchain.conversation import Conversation
from nexora_langchain.model import create_model
from nexora_langchain.prompts import AGENT_SYSTEM_PROMPT, extraction_prompt, prompt, tool_prompt
from nexora_langchain.schemas import MachineQuery
from nexora_langchain.tools import MACHINE_TOOLS, input_schema


def print_metrics(raw: AIMessage | None, duration: float) -> None:
    usage = raw.usage_metadata if raw is not None else None
    print(f"Input tokens: {usage['input_tokens'] if usage else 'unavailable'}")
    print(f"Output tokens: {usage['output_tokens'] if usage else 'unavailable'}")
    print(f"Total tokens: {usage['total_tokens'] if usage else 'unavailable'}")
    print(f"Client-side execution duration: {duration:.3f} s")


def run_extraction(chain: Runnable, question: str) -> None:
    start = perf_counter()
    try:
        result = chain.invoke({"question": question})
    except ValidationError:
        print("Extraction failed validation against MachineQuery.")
        return
    except Exception as error:
        print(f"Extraction request failed ({type(error).__name__}). Please try again.")
        return
    duration = perf_counter() - start

    if not isinstance(result, dict):
        print("Extraction failed. Missing structured result.")
        return

    raw = result.get("raw")
    parsed = result.get("parsed")
    error = result.get("parsing_error")
    if isinstance(error, ValidationError):
        print("Extraction failed validation against MachineQuery.")
    elif error is not None:
        print(f"Could not parse extraction ({type(error).__name__}).")
    elif not isinstance(parsed, MachineQuery):
        print("Extraction failed. Missing parsed MachineQuery.")
    else:
        print(f"Parsed type: {type(parsed).__name__}")
        print(parsed.model_dump_json(indent=2))
    print_metrics(raw if isinstance(raw, AIMessage) else None, duration)


def print_tool_schemas() -> None:
    for item in MACHINE_TOOLS:
        print(f"Python type: {type(item)}")
        print(f"Name: {item.name}")
        print(f"Description: {item.description}")
        print(json.dumps(input_schema(item), indent=2))


def inspect_tools(chain: Runnable, question: str) -> None:
    start = perf_counter()
    try:
        response = chain.invoke({"question": question})
    except Exception as error:
        print(f"Tool inspection failed ({type(error).__name__}). No tools were executed.")
        return
    duration = perf_counter() - start

    if response.text:
        print(f"Nexora: {response.text}")
    print(f"Requested tools: {len(response.tool_calls)}")
    for request in response.tool_calls:
        print(json.dumps(request, indent=2, ensure_ascii=False))
    if response.invalid_tool_calls:
        print(f"Invalid tool calls: {len(response.invalid_tool_calls)}")
        for invalid in response.invalid_tool_calls:
            print(json.dumps(invalid, indent=2, ensure_ascii=False))
    print("Inspection only. Tools were NOT executed.")
    print_metrics(response, duration)


def main() -> None:
    try:
        run_chat()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")


def run_chat() -> None:
    model = create_model(load_config())
    chain = prompt | model
    structured_model = model.with_structured_output(MachineQuery, include_raw=True)
    extraction_chain = extraction_prompt | structured_model
    model_with_tools = model.bind_tools(MACHINE_TOOLS)
    inspection_chain = tool_prompt | model_with_tools
    agent = create_agent(model=model, tools=MACHINE_TOOLS, system_prompt=AGENT_SYSTEM_PROMPT)
    agent_history: list[BaseMessage] = []
    conversation = Conversation()
    print("Nexora Manufacturing | /reset clears both histories | /exit quits")
    print("/agent <question> runs read-only tools on simulated data")
    print("/extract <question> | /tools <question> inspects requests | /tools-schema lists schemas")

    input_prompt = "\033[1;96mYou:\033[0m " if sys.stdout.isatty() else "You: "
    fast_blanks = 0
    while True:
        prompt_start = monotonic()
        text = input(input_prompt).strip()
        if not text:
            # A terminal feeding blank lines continuously can flood the screen.
            fast_blanks = fast_blanks + 1 if monotonic() - prompt_start < 0.1 else 0
            if fast_blanks >= 5:
                print("Repeated rapid blank input. Exiting to prevent a prompt loop.")
                return
            continue
        fast_blanks = 0
        if text == "/exit":
            return
        if text == "/reset":
            conversation.reset()
            agent_history.clear()
            print(f"Conversation reset. History messages: {len(conversation)}")
            print("Agent history cleared.")
            continue

        command, *args = text.split(maxsplit=1)
        if command == "/tools-schema":
            print_tool_schemas()
            continue
        if command in {"/extract", "/tools", "/agent"}:
            if not args:
                print(f"Usage: {command} <question>")
            elif command == "/agent":
                run_agent(agent, agent_history, args[0])
            elif command == "/tools":
                inspect_tools(inspection_chain, args[0])
            else:
                run_extraction(extraction_chain, args[0])
            continue

        history = conversation.messages
        # The template adds one system message and one current human message.
        prompt_count = len(history) + 2
        start = perf_counter()
        try:
            response = chain.invoke({"history": history, "user_input": text})
        except Exception as error:
            print(f"Request failed ({type(error).__name__}). History unchanged. Please try again.")
            continue
        duration = perf_counter() - start

        conversation.append_turn(HumanMessage(content=text), response)
        print(f"Nexora: {response.text}")
        print_metrics(response, duration)
        print(f"History messages: {len(history)} before, {len(conversation)} after")
        print(f"Prompt messages sent: {prompt_count}")
