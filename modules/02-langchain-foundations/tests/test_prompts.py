from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from nexora_langchain.conversation import Conversation
from nexora_langchain.prompts import SYSTEM_PROMPT, prompt


def test_empty_history_and_reset_render_the_same_prompt() -> None:
    conversation = Conversation()
    text = "Explain {history} in plain language."
    fresh = prompt.format_messages(history=conversation.messages, user_input=text)
    assert fresh == [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=text)]
    assert conversation.messages == []

    conversation.append_turn(HumanMessage(content=text), AIMessage(content="Earlier exchanges."))
    conversation.reset()
    assert prompt.format_messages(history=conversation.messages, user_input=text) == fresh


def test_follow_up_inserts_completed_turns_between_system_and_current_input() -> None:
    conversation = Conversation()
    first = HumanMessage(content="My name is Fred.")
    greeting = AIMessage(content="Hello Fred.", id="reply-1", response_metadata={"latency": 10})
    second = HumanMessage(content="What is predictive maintenance?")
    explanation = AIMessage(content="Use trends to anticipate failures.")
    conversation.append_turn(first, greeting)
    conversation.append_turn(second, explanation)

    text = "Which trends?"
    messages = prompt.format_messages(history=conversation.messages, user_input=text)
    assert messages == [
        SystemMessage(content=SYSTEM_PROMPT),
        first,
        greeting,
        second,
        explanation,
        HumanMessage(content=text),
    ]
    assert conversation.messages == [first, greeting, second, explanation]
