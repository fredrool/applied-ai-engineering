import re
from collections.abc import Callable
from typing import Any

from nexora_tool_calling.bedrock_client import BedrockClient
from nexora_tool_calling.conversation import Conversation, Message
from nexora_tool_calling.observability import TurnError, TurnMetrics
from nexora_tool_calling.prompts import SYSTEM_PROMPT
from nexora_tool_calling.tools.definitions import TOOL_CONFIG
from nexora_tool_calling.tools.registry import dispatch

MAX_INVOCATIONS = 10


def _read_message(response: dict[str, Any]) -> tuple[Message, list[dict[str, Any]]]:
    reason = response.get("stopReason")
    if reason == "max_tokens":
        raise TurnError("Bedrock reached max_tokens before completing the answer.", "MAX_TOKENS")
    if reason not in ("end_turn", "tool_use"):
        raise TurnError("Unexpected Bedrock stop reason.", "UNEXPECTED_STOP")

    output = response.get("output")
    message = output.get("message") if isinstance(output, dict) else None
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise TurnError("Missing or invalid Bedrock assistant message.")
    content = message.get("content")
    if not isinstance(content, list) or not content:
        raise TurnError("Missing or empty Bedrock message content.")

    requests = []
    seen_ids: set[str] = set()
    has_text = False
    for block in content:
        if not isinstance(block, dict) or len(block) != 1:
            raise TurnError("Malformed Bedrock content block.")
        if "toolResult" in block or "SDK_UNKNOWN_MEMBER" in block:
            raise TurnError("Unexpected Bedrock assistant content block.")
        if "text" in block:
            if not isinstance(block["text"], str):
                raise TurnError("Invalid Bedrock text block.")
            has_text |= bool(block["text"].strip())
        if "toolUse" not in block:
            continue
        request = block["toolUse"]
        if not isinstance(request, dict):
            raise TurnError("Malformed tool request.")
        identifier = request.get("toolUseId")
        name = request.get("name")
        if (
            not isinstance(identifier, str)
            or not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,64}", identifier)
            or identifier in seen_ids
            or not isinstance(name, str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name)
            or "input" not in request
        ):
            raise TurnError("Invalid tool request or duplicate toolUseId.")
        seen_ids.add(identifier)
        requests.append(request)

    if reason == "end_turn" and (requests or not has_text):
        raise TurnError("Expected a complete text answer without pending tools.")
    if reason == "tool_use" and not requests:
        raise TurnError("Bedrock requested tool use without a valid toolUse block.")
    return message, requests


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
        with self.metrics.turn():
            return self._run_turn(text)

    def _run_turn(self, text: str) -> Message:
        # Keep the session unchanged until the model completes the entire turn.
        turn = Conversation()
        turn.add_user_message(text)
        history = self.conversation.messages
        while self.metrics.invocations < MAX_INVOCATIONS:
            with self.metrics.invocation() as call:
                response = self.client.converse(history + turn.messages, SYSTEM_PROMPT, TOOL_CONFIG)
                if not isinstance(response, dict):
                    raise TurnError("Invalid Bedrock response.")
                call.record_response(response)
                message, requests = _read_message(response)
            turn.add_assistant_message(message)
            if not requests:
                self.conversation.append_turn(turn)
                return message

            results = []
            for request in requests:
                with self.metrics.tool(request["name"], request["toolUseId"]) as tool:
                    data = dispatch(request["name"], request.get("input"))
                    if "error" in data:
                        tool.error_code = data["error"]["code"]
                result = {
                    "toolUseId": request["toolUseId"],
                    "status": "error" if "error" in data else "success",
                    "content": [{"json": data}],
                }
                results.append({"toolResult": result})
                if self.on_tool:
                    self.on_tool(request, result)
            turn.add_tool_results(results)

        raise TurnError(
            f"Reached the limit of {MAX_INVOCATIONS} Bedrock invocations.", "INVOCATION_LIMIT"
        )
