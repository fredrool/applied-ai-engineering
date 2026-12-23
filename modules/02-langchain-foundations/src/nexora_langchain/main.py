from time import monotonic, perf_counter

from langchain_core.messages import HumanMessage

from nexora_langchain.config import load_config
from nexora_langchain.conversation import Conversation
from nexora_langchain.model import create_model


def main() -> None:
    try:
        run_chat()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")


def run_chat() -> None:
    model = create_model(load_config())
    conversation = Conversation()
    print("Nexora Manufacturing | /reset clears history | /exit quits")

    fast_blanks = 0
    while True:
        prompt_start = monotonic()
        text = input("You: ").strip()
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
            print(f"Conversation reset. Messages: {len(conversation)}")
            continue

        question = HumanMessage(content=text)
        messages = conversation.messages
        messages.append(question)
        start = perf_counter()
        try:
            response = model.invoke(messages)
        except Exception as error:
            print(f"Request failed ({type(error).__name__}). History unchanged. Please try again.")
            continue
        duration = perf_counter() - start

        conversation.append_turn(question, response)
        usage = response.usage_metadata
        print(f"Nexora: {response.text}")
        print(f"Input tokens: {usage['input_tokens'] if usage else 'unavailable'}")
        print(f"Output tokens: {usage['output_tokens'] if usage else 'unavailable'}")
        print(f"Total tokens: {usage['total_tokens'] if usage else 'unavailable'}")
        print(f"Client-side execution duration: {duration:.3f} s")
        print(f"Messages: {len(conversation)}")
