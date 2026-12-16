from nexora_tool_calling.conversation import Conversation


def test_new_conversation_is_empty() -> None:
    assert Conversation().messages == []


def test_history_preserves_order_and_content_blocks() -> None:
    conversation = Conversation()
    conversation.add_user_message("What is downtime?")
    first_request = conversation.messages
    assistant = {
        "role": "assistant",
        "content": [{"text": "Time out of service."}, {"text": "It can be planned."}],
    }
    conversation.add_assistant_message(assistant)
    conversation.add_user_message("Give an example.")

    assert first_request == [{"role": "user", "content": [{"text": "What is downtime?"}]}]
    assert conversation.messages == [
        first_request[0],
        assistant,
        {"role": "user", "content": [{"text": "Give an example."}]},
    ]


def test_reset_clears_both_roles() -> None:
    conversation = Conversation()
    conversation.add_user_message("Status?")
    conversation.add_assistant_message({"role": "assistant", "content": [{"text": "Unknown."}]})
    conversation.reset()
    assert conversation.messages == []
