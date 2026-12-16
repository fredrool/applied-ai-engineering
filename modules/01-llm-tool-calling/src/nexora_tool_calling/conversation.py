from typing import Any

type Message = dict[str, Any]


class Conversation:
    def __init__(self) -> None:
        self._messages: list[Message] = []

    @property
    def messages(self) -> list[Message]:
        return self._messages.copy()

    def add_user_message(self, text: str) -> None:
        self._messages.append({"role": "user", "content": [{"text": text}]})

    def add_assistant_message(self, message: Message) -> None:
        self._messages.append(message)

    def reset(self) -> None:
        self._messages.clear()
