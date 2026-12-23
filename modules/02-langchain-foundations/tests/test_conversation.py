from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from nexora_langchain.conversation import Conversation
from nexora_langchain.prompts import SYSTEM_PROMPT


def test_history_and_reset() -> None:
    conversation = Conversation()
    system = SystemMessage(content=SYSTEM_PROMPT)
    assert conversation.messages == [system]

    question = HumanMessage(content="What is predictive maintenance?")
    answer = AIMessage(
        content=[{"type": "text", "text": "Use trends to anticipate failures."}],
        id="reply-1",
        response_metadata={"metrics": {"latencyMs": [200]}},
        usage_metadata={"input_tokens": 12, "output_tokens": 9, "total_tokens": 21},
    )
    follow_up = HumanMessage(content="Which trends?")
    reply = AIMessage(content="Vibration over time.")
    conversation.append_turn(question, answer)
    conversation.append_turn(follow_up, reply)
    assert conversation.messages == [system, question, answer, follow_up, reply]

    snapshot = conversation.messages
    snapshot[0].content = "changed"
    snapshot[2].response_metadata["metrics"]["latencyMs"].clear()
    snapshot.clear()
    assert conversation.messages == [system, question, answer, follow_up, reply]
    answer.response_metadata.clear()
    assert conversation.messages[2].response_metadata == {"metrics": {"latencyMs": [200]}}

    conversation.reset()
    assert conversation.messages == [system]
    assert len(conversation) == 1
