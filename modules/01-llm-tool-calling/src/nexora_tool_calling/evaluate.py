"""Run the native agent against the module's behavioral scenarios."""

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from botocore.exceptions import BotoCoreError, ClientError
from pydantic import BaseModel, Field, StringConstraints, TypeAdapter, ValidationError

from nexora_tool_calling.agent import Agent, TurnError
from nexora_tool_calling.bedrock_client import BedrockClient
from nexora_tool_calling.config import load_config
from nexora_tool_calling.main import aws_error_message
from nexora_tool_calling.observability import TurnMetrics, cli_logging

DATASET = Path(__file__).resolve().parents[2] / "evaluations" / "scenarios.json"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ExpectedCall(BaseModel, extra="forbid"):
    name: Text
    input: dict[str, Any]


class Selection(BaseModel, extra="forbid"):
    any_of: list[list[ExpectedCall]] = Field(min_length=1)


class Scenario(BaseModel, extra="forbid"):
    id: Text
    conversation_setup: list[Text]
    user_prompt: Text
    expected_tool_selection: Selection
    expected_facts: list[Text] = Field(min_length=1)
    behavioral_constraints: list[Text] = Field(min_length=1)


def load_scenarios(path: Path = DATASET) -> list[Scenario]:
    scenarios = TypeAdapter(list[Scenario]).validate_json(path.read_bytes())
    if not scenarios or len({s.id for s in scenarios}) != len(scenarios):
        raise ValueError("Expected a nonempty dataset with unique scenario IDs.")
    return scenarios


def _call_key(name: str, arguments: object) -> tuple[str, str]:
    if isinstance(arguments, dict) and isinstance(arguments.get("machine_id"), str):
        arguments = {**arguments, "machine_id": arguments["machine_id"].strip().upper()}
    return name, json.dumps(arguments, sort_keys=True)


def matches(selection: Selection, calls: list[dict[str, Any]]) -> bool:
    actual = Counter(_call_key(call["name"], call["input"]) for call in calls)
    return any(
        actual == Counter(_call_key(call.name, call.input) for call in alternative)
        for alternative in selection.any_of
    )


class Result(BaseModel):
    scenario: Scenario
    setup_metrics: list[TurnMetrics] = Field(default_factory=list)
    metrics: TurnMetrics | None = None
    actual_calls: list[dict[str, Any]] = Field(default_factory=list)
    response: str | None = None
    failure_stage: Literal["setup", "execution"] | None = None
    tool_selection: Literal["PASS", "FAIL", "NOT_EVALUATED"] = "NOT_EVALUATED"
    facts_status: str = "REQUIRES_REVIEW"
    constraints_status: str = "REQUIRES_REVIEW"


def run_scenario(client: BedrockClient, scenario: Scenario) -> Result:
    agent = Agent(client)
    result = Result(scenario=scenario)
    for prompt in scenario.conversation_setup:
        if prompt == "/reset":
            agent.conversation.reset()
            continue
        try:
            agent.run_turn(prompt)
        except (TurnError, BotoCoreError, ClientError):
            result.failure_stage = "setup"
            return result
        finally:
            result.setup_metrics.append(agent.metrics)

    def capture(request: dict[str, Any], _: dict[str, Any]) -> None:
        result.actual_calls.append({"name": request["name"], "input": request["input"]})

    agent.on_tool = capture
    try:
        message = agent.run_turn(scenario.user_prompt)
    except (TurnError, BotoCoreError, ClientError):
        result.failure_stage = "execution"
        return result
    finally:
        result.metrics = agent.metrics

    result.response = "\n".join(block["text"] for block in message["content"] if "text" in block)
    matched = matches(scenario.expected_tool_selection, result.actual_calls)
    result.tool_selection = "PASS" if matched else "FAIL"
    return result


def totals(turns: list[TurnMetrics]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "turns": len(turns),
        "invocations": sum(t.invocations for t in turns),
        "duration_ms": sum(t.duration_ms for t in turns if t.duration_ms is not None),
        "tool_requests": sum(t.tool_requests for t in turns),
        "tool_errors": sum(t.tool_errors for t in turns),
        "agent_failures": sum(t.error_code is not None for t in turns),
    }
    for key in ("input_tokens", "output_tokens"):
        values = [getattr(t, key) for t in turns if getattr(t, key) is not None]
        summary[key] = sum(values) if values else None
        summary[f"{key}_reported_invocations"] = sum(t.reported.get(key, 0) for t in turns)
    return summary


def summarize(results: list[Result]) -> dict[str, Any]:
    passed = sum(r.tool_selection == "PASS" for r in results)
    return {
        "scenarios": len(results),
        "tool_selection_passes": passed,
        "tool_selection_pass_rate": passed / len(results),
        "agent_failures": sum(r.failure_stage is not None for r in results),
        "setup": totals([turn for r in results for turn in r.setup_metrics]),
        "evaluated": totals([r.metrics for r in results if r.metrics is not None]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List scenarios offline")
    mode.add_argument("--scenario", metavar="ID", help="Run one scenario on Bedrock")
    mode.add_argument("--all", action="store_true", help="Run all scenarios on Bedrock")
    parser.add_argument("--output", type=Path, metavar="PATH", help="Write a JSON report")
    args = parser.parse_args(argv)
    if args.output and (args.list or not (args.all or args.scenario)):
        parser.error("--output requires --scenario or --all")
    if not (args.list or args.all or args.scenario):
        parser.print_help()
        return 0
    try:
        scenarios = load_scenarios()
    except (OSError, ValueError) as error:
        parser.error(f"Cannot load scenarios: {error}")
    if args.list:
        for scenario in scenarios:
            print(f"{scenario.id}  {scenario.user_prompt}")
        return 0
    if args.scenario:
        scenarios = [s for s in scenarios if s.id == args.scenario]
        if not scenarios:
            parser.error("Unknown scenario ID. Use --list to see available scenarios.")
    if args.output:
        if args.output.resolve() == DATASET.resolve():
            parser.error("Output must differ from the scenario dataset.")
        if not args.output.parent.is_dir() or args.output.is_dir():
            parser.error("Choose an output file in an existing directory.")

    try:
        config = load_config()
        client = BedrockClient(config)
    except ValidationError:
        parser.error("Check AWS_REGION, BEDROCK_MODEL_ID and BEDROCK_MAX_TOKENS.")
    except (BotoCoreError, ClientError) as error:
        parser.error(aws_error_message(error))

    results = []
    with cli_logging():
        for scenario in scenarios:
            result = run_scenario(client, scenario)
            results.append(result)
            print(f"{scenario.id} | Tool selection: {result.tool_selection}")
            if result.failure_stage:
                turn = result.metrics or result.setup_metrics[-1]
                print(f"Failed during {result.failure_stage}: {turn.error_code}")
            if result.tool_selection != "PASS":
                print("Expected:", scenario.expected_tool_selection.model_dump_json())
                print("Actual:", json.dumps(result.actual_calls))
            print("Response:", result.response)
            print("Facts (REQUIRES_REVIEW):", *scenario.expected_facts, sep="\n  ")
            print("Constraints (REQUIRES_REVIEW):", *scenario.behavioral_constraints, sep="\n  ")

    summary = summarize(results)
    print(json.dumps(summary, indent=2))
    if args.output:
        report = {
            "timestamp": datetime.now(UTC).isoformat(),
            "model": config.model_dump(),
            "summary": summary,
            "results": [r.model_dump(mode="json") for r in results],
        }
        try:
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
        except OSError as error:
            parser.error(f"Cannot write report: {error}")
    return int(summary["agent_failures"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
