import sys
from time import monotonic, perf_counter

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import Runnable
from pydantic import ValidationError

from nexora_langchain.config import load_config
from nexora_langchain.conversation import Conversation
from nexora_langchain.model import create_model
from nexora_langchain.prompts import extraction_prompt, prompt
from nexora_langchain.schemas import MachineQuery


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
    conversation = Conversation()
    print("Nexora Manufacturing | /extract <question> | /reset clears history | /exit quits")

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
            print(f"Conversation reset. History messages: {len(conversation)}")
            continue

        command, *args = text.split(maxsplit=1)
        if command == "/extract":
            if args:
                run_extraction(extraction_chain, args[0])
            else:
                print("Usage: /extract <question>")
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
