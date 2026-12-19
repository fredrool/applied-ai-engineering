import json
import logging
import os
import re
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from time import perf_counter
from typing import Any
from uuid import uuid4

_logger = logging.getLogger(__name__)
_logger.addHandler(logging.NullHandler())


@contextmanager
def cli_logging() -> Generator[None, None, None]:
    """Send only our events to stderr, leaving SDK and root logging untouched."""
    level = os.getenv("NEXORA_LOG_LEVEL", "INFO").strip().upper()
    levels = logging.getLevelNamesMapping()
    previous = _logger.level, _logger.propagate
    handler = logging.StreamHandler()
    _logger.setLevel(levels.get(level) or logging.INFO)
    _logger.propagate = False
    _logger.addHandler(handler)
    try:
        yield
    finally:
        _logger.removeHandler(handler)
        handler.close()
        _logger.setLevel(previous[0])
        _logger.propagate = previous[1]


class TurnError(Exception):
    """Bedrock did not produce a complete turn."""

    def __init__(self, message: str, code: str = "INVALID_RESPONSE") -> None:
        super().__init__(message)
        self.code = code


def _error_code(error: BaseException) -> str:
    if isinstance(error, TurnError):
        return error.code
    response = getattr(error, "response", None)
    detail = response.get("Error") if isinstance(response, dict) else None
    code = detail.get("Code") if isinstance(detail, dict) else None
    if isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", code):
        return code
    return type(error).__name__


def _measurement(section: object, key: str) -> int | None:
    value = section.get(key) if isinstance(section, dict) else None
    return value if type(value) is int and value >= 0 else None


@dataclass
class Invocation:
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    sdk_retries: int | None = None
    stop_reason: str | None = None

    def record_response(self, response: dict[str, Any]) -> None:
        usage = response.get("usage")
        metrics = response.get("metrics")
        self.input_tokens = _measurement(usage, "inputTokens")
        self.output_tokens = _measurement(usage, "outputTokens")
        self.latency_ms = _measurement(metrics, "latencyMs")
        self.cache_read_tokens = _measurement(usage, "cacheReadInputTokens")
        self.cache_write_tokens = _measurement(usage, "cacheWriteInputTokens")
        self.sdk_retries = _measurement(response.get("ResponseMetadata"), "RetryAttempts")
        reason = response.get("stopReason")
        if isinstance(reason, str) and re.fullmatch(r"[a-z_]{1,64}", reason):
            self.stop_reason = reason

        if (
            not isinstance(usage, dict)
            or "inputTokens" not in usage
            or "outputTokens" not in usage
            or not isinstance(metrics, dict)
            or "latencyMs" not in metrics
        ):
            raise TurnError("Missing Bedrock usage or latency.")
        if None in (self.input_tokens, self.output_tokens, self.latency_ms):
            raise TurnError("Invalid Bedrock usage or latency.")


@dataclass
class ToolExecution:
    name: str
    tool_use_id: str
    error_code: str | None = None
    duration_ms: float = 0.0


@dataclass
class TurnMetrics:
    turn_id: str = field(default_factory=lambda: uuid4().hex)
    invocations: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    sdk_retries: int | None = None
    reported: dict[str, int] = field(default_factory=dict)
    stop_reasons: list[str | None] = field(default_factory=list)
    client_ms: float = 0.0
    tool_requests: int = 0
    tool_errors: int = 0
    tool_ms: float = 0.0
    duration_ms: float | None = None
    error_code: str | None = None

    def _emit(self, event: str, operation_id: str, status: str, **fields: Any) -> None:
        level = logging.INFO
        if status == "error":
            level = logging.WARNING if event == "tool_execution_failed" else logging.ERROR
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "event": event,
            "turn_id": self.turn_id,
            "operation_id": operation_id,
            "status": status,
            **fields,
        }
        _logger.log(level, json.dumps(record))

    @contextmanager
    def turn(self) -> Generator[None, None, None]:
        start = perf_counter()
        self._emit("agent_turn_started", "turn", "started")
        try:
            yield
        except BaseException as error:
            self.error_code = _error_code(error)
            raise
        finally:
            self.duration_ms = (perf_counter() - start) * 1000
            totals = asdict(self)
            totals.pop("turn_id")
            if self.error_code:
                self._emit("agent_turn_failed", "turn", "error", **totals)
            else:
                self._emit("agent_turn_completed", "turn", "success", **totals)

    @contextmanager
    def invocation(self) -> Generator[Invocation, None, None]:
        self.invocations += 1
        operation = f"llm-{self.invocations}"
        call = Invocation()
        self._emit("llm_invocation_started", operation, "started")
        code = None
        start = perf_counter()
        try:
            yield call
        except BaseException as error:
            code = _error_code(error)
            response = getattr(error, "response", None)
            if isinstance(response, dict):
                call.sdk_retries = _measurement(response.get("ResponseMetadata"), "RetryAttempts")
            raise
        finally:
            elapsed = (perf_counter() - start) * 1000
            self.client_ms += elapsed
            self.stop_reasons.append(call.stop_reason)
            measurements = asdict(call)
            for key, value in measurements.items():
                if key != "stop_reason" and value is not None:
                    setattr(self, key, (getattr(self, key) or 0) + value)
                    self.reported[key] = self.reported.get(key, 0) + 1
            self._emit(
                "llm_invocation_failed" if code else "llm_invocation_completed",
                operation,
                "error" if code else "success",
                duration_ms=elapsed,
                error_code=code,
                **measurements,
            )

    @contextmanager
    def tool(self, name: str, tool_use_id: str) -> Generator[ToolExecution, None, None]:
        self.tool_requests += 1
        operation = f"tool-{self.tool_requests}"
        parent = f"llm-{self.invocations}"
        tool = ToolExecution(name, tool_use_id)
        self._emit(
            "tool_execution_started",
            operation,
            "started",
            parent_id=parent,
            name=name,
            tool_use_id=tool_use_id,
        )
        start = perf_counter()
        try:
            yield tool
        except BaseException as error:
            tool.error_code = _error_code(error)
            raise
        finally:
            tool.duration_ms = (perf_counter() - start) * 1000
            self.tool_ms += tool.duration_ms
            if tool.error_code:
                self.tool_errors += 1
            self._emit(
                "tool_execution_failed" if tool.error_code else "tool_execution_completed",
                operation,
                "error" if tool.error_code else "success",
                parent_id=parent,
                **asdict(tool),
            )
