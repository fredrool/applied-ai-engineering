from langchain_core.messages import AIMessage, HumanMessage

from nexora_langchain.conversation import Conversation


def test_history_and_reset() -> None:
    conversation = Conversation()
    assert conversation.messages == []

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
    assert conversation.messages == [question, answer, follow_up, reply]

    snapshot = conversation.messages
    snapshot[0].content = "changed"
    snapshot[1].response_metadata["metrics"]["latencyMs"].clear()
    snapshot.clear()
    assert conversation.messages == [question, answer, follow_up, reply]
    answer.response_metadata.clear()
    assert conversation.messages[1].response_metadata == {"metrics": {"latencyMs": [200]}}

    conversation.reset()
    assert conversation.messages == []
    assert len(conversation) == 0
