from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableSequence

from nexora_langchain.prompts import prompt


def test_text_parser_returns_only_the_text_of_the_same_reply() -> None:
    reply = AIMessage(
        content="Current machine data is unavailable.",
        usage_metadata={"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
        response_metadata={"stopReason": "end_turn"},
    )
    model = RunnableLambda(lambda _: reply)
    chain = prompt | model
    assert isinstance(chain, RunnableSequence)
    message = chain.invoke({"history": [], "user_input": "Is CNC-002 running?"})
    assert isinstance(message, AIMessage)
    assert message is reply
    assert message.usage_metadata == {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25}
    assert message.response_metadata == {"stopReason": "end_turn"}
    assert message.tool_calls == []

    text = StrOutputParser().invoke(message)
    assert isinstance(text, str)
    assert text == "Current machine data is unavailable."
    assert not hasattr(text, "usage_metadata")
