from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from nexora_tool_calling.bedrock_client import BedrockClient
from nexora_tool_calling.conversation import Conversation, Message
from nexora_tool_calling.prompts import SYSTEM_PROMPT
from nexora_tool_calling.tools.definitions import TOOL_CONFIG
from nexora_tool_calling.tools.registry import dispatch

MAX_INVOCATIONS = 10


class TurnError(Exception):
    """Bedrock did not produce a complete turn."""


@dataclass
class TurnMetrics:
    invocations: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


class Agent:
    def __init__(
        self,
        client: BedrockClient,
        on_tool: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
    ) -> None:
        self.client = client
        self.on_tool = on_tool
        self.conversation = Conversation()
        self.metrics = TurnMetrics()

    def run_turn(self, text: str) -> Message:
        self.metrics = TurnMetrics()
        # Keep the session unchanged until the model completes the entire turn.
        turn = Conversation()
        turn.add_user_message(text)
        history = self.conversation.messages
        while self.metrics.invocations < MAX_INVOCATIONS:
            self.metrics.invocations += 1
            response = self.client.converse(history + turn.messages, SYSTEM_PROMPT, TOOL_CONFIG)
            self.metrics.input_tokens += response["usage"]["inputTokens"]
            self.metrics.output_tokens += response["usage"]["outputTokens"]
            self.metrics.latency_ms += response["metrics"]["latencyMs"]

            reason = response["stopReason"]
            if reason not in ("end_turn", "tool_use"):
                raise TurnError(f"Unexpected Bedrock stop reason: {reason}")
            message = response["output"]["message"]
            turn.add_assistant_message(message)
            requests = [block["toolUse"] for block in message["content"] if "toolUse" in block]

            if reason == "end_turn":
                if requests:
                    raise TurnError("Unexpected tool request in final answer.")
                self.conversation.append_turn(turn)
                return message

            if not requests:
                raise TurnError("Bedrock requested tool use without a toolUse block.")

            results = []
            for request in requests:
                data = dispatch(request["name"], request.get("input"))
                result = {
                    "toolUseId": request["toolUseId"],
                    "status": "error" if "error" in data else "success",
                    "content": [{"json": data}],
                }
                results.append({"toolResult": result})
                if self.on_tool:
                    self.on_tool(request, result)
            turn.add_tool_results(results)

        raise TurnError(f"Reached the limit of {MAX_INVOCATIONS} Bedrock invocations.")
