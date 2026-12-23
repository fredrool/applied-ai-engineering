from copy import deepcopy

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from nexora_langchain.prompts import SYSTEM_PROMPT


class Conversation:
    def __init__(self) -> None:
        self._messages: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)]

    @property
    def messages(self) -> list[BaseMessage]:
        """Return a snapshot so callers cannot mutate stored messages or metadata."""
        return deepcopy(self._messages)

    def __len__(self) -> int:
        return len(self._messages)

    def append_turn(self, question: HumanMessage, answer: AIMessage) -> None:
        self._messages.extend(deepcopy([question, answer]))

    def reset(self) -> None:
        del self._messages[1:]
