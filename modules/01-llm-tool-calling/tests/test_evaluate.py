import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from botocore.exceptions import ClientError
from pydantic import ValidationError

from nexora_tool_calling.bedrock_client import BedrockClient
from nexora_tool_calling.config import BedrockConfig
from nexora_tool_calling.evaluate import (
    Scenario,
    Selection,
    load_scenarios,
    main,
    matches,
    run_scenario,
    summarize,
)


def lookup(machine_id: str) -> dict[str, Any]:
    return {"name": "get_machine_status", "input": {"machine_id": machine_id}}


def reply(*calls: dict[str, Any]) -> dict[str, Any]:
    blocks = [{"toolUse": {"toolUseId": f"id-{i}", **call}} for i, call in enumerate(calls)]
    return {
        "stopReason": "tool_use" if calls else "end_turn",
        "output": {"message": {"role": "assistant", "content": blocks or [{"text": "Answer"}]}},
        "usage": {"inputTokens": 5, "outputTokens": 2},
        "metrics": {"latencyMs": 10},
    }


@pytest.fixture
def scenarios() -> dict[str, Scenario]:
    return {s.id: s for s in load_scenarios()}


def test_dataset_validation(tmp_path: Path, scenarios: dict[str, Scenario]) -> None:
    path = tmp_path / "cases.json"
    case = scenarios["general-downtime"].model_dump()
    path.write_text(json.dumps([case, case]), encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        load_scenarios(path)
    case["expected_tool_selection"]["any_of"] = []
    path.write_text(json.dumps([case]), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_scenarios(path)


def test_call_multiset_and_alternatives(scenarios: dict[str, Scenario]) -> None:
    selection = scenarios["compare-vibration"].expected_tool_selection
    first, second = lookup("cnc-001"), lookup("Rob-001")
    assert matches(selection, [second, first])
    assert matches(selection, [{"name": "list_machines", "input": {}}])
    assert not matches(selection, [first, first])
    assert not matches(selection, [first, second, second])
    assert not matches(selection, [{"name": "list_machines", "input": {"extra": True}}])
    wrong_case = {"name": "get_machines_by_status", "input": {"status": "running"}}
    assert not matches(selection, [wrong_case])
    assert not matches(selection, [])
    repeated = Selection.model_validate({"any_of": [[first, first]]})
    assert matches(repeated, [first, first])
    assert not matches(repeated, [first])
    direct = scenarios["general-downtime"].expected_tool_selection
    assert matches(direct, [])
    assert not matches(direct, [first])


@pytest.mark.parametrize("case", ["follow-up", "reset-reference"])
def test_setup_and_isolation(case: str, scenarios: dict[str, Scenario]) -> None:
    client = Mock(spec=BedrockClient)
    client.converse.side_effect = [reply(lookup("ROB-001")), reply(), reply(), reply()]
    result = run_scenario(client, scenarios[case])
    assert client.converse.call_count == 3
    messages = client.converse.call_args.args[0]
    assert messages[-1] == {
        "role": "user",
        "content": [{"text": "What was its vibration reading?"}],
    }
    assert len(messages) == (1 if case == "reset-reference" else 5)
    assert result.actual_calls == []
    assert result.tool_selection == "PASS"
    assert result.response == "Answer"
    assert result.setup_metrics[0].tool_requests == 1
    assert result.metrics and result.metrics.tool_requests == 0
    summary = summarize([result])
    assert summary["setup"]["input_tokens"] == 10
    assert summary["evaluated"]["input_tokens"] == 5
    run_scenario(client, scenarios["general-downtime"])
    assert len(client.converse.call_args.args[0]) == 1


def test_multiple_rounds_and_recoverable_error(scenarios: dict[str, Scenario]) -> None:
    client = Mock(spec=BedrockClient)
    client.converse.side_effect = [reply(lookup("cnc-999")), reply(lookup("CNC-003")), reply()]
    result = run_scenario(client, scenarios["partial-lookup"])
    assert result.tool_selection == "PASS"
    assert result.actual_calls == [lookup("cnc-999"), lookup("CNC-003")]
    assert result.metrics and result.metrics.invocations == 3
    assert result.metrics.tool_errors == 1
    assert result.failure_stage is None


def test_failed_turn_preserves_calls_and_setup_failure_skips_prompt(
    scenarios: dict[str, Scenario],
) -> None:
    client = Mock(spec=BedrockClient)
    failure = ClientError({"Error": {"Code": "ThrottlingException"}}, "Converse")
    client.converse.side_effect = [failure, reply(lookup("CNC-001")), failure]
    setup = run_scenario(client, scenarios["follow-up"])
    assert setup.failure_stage == "setup"
    assert setup.metrics is None
    assert setup.setup_metrics[0].error_code == "ThrottlingException"
    assert client.converse.call_count == 1
    final = run_scenario(client, scenarios["single-status"])
    assert final.failure_stage == "execution"
    assert final.tool_selection == "NOT_EVALUATED"
    assert final.actual_calls == [lookup("CNC-001")]
    summary = summarize([setup, final])
    assert summary["agent_failures"] == 2
    assert summary["tool_selection_pass_rate"] == 0
    assert summary["setup"]["input_tokens"] is None
    assert summary["evaluated"]["input_tokens"] == 5
    assert summary["evaluated"]["input_tokens_reported_invocations"] == 1
    assert summary["evaluated"]["invocations"] == 2


def test_offline_modes(capsys: pytest.CaptureFixture[str]) -> None:
    with patch("nexora_tool_calling.evaluate.BedrockClient") as client:
        assert main([]) == 0
        assert "--scenario" in capsys.readouterr().out
        assert main(["--list"]) == 0
        assert "reset-reference" in capsys.readouterr().out
        with pytest.raises(SystemExit):
            main(["--scenario", "missing"])
        client.assert_not_called()


def test_report_and_mismatch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "report.json"
    with (
        patch("nexora_tool_calling.evaluate.load_config", return_value=BedrockConfig()),
        patch("nexora_tool_calling.evaluate.BedrockClient") as client,
    ):
        client.return_value.converse.side_effect = [reply(lookup("CNC-002")), reply()]
        assert main(["--scenario", "single-status", "--output", str(path)]) == 0

    output = capsys.readouterr().out
    assert "Expected:" in output and "Actual:" in output
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["summary"]["tool_selection_pass_rate"] == 0
    result = report["results"][0]
    assert result["tool_selection"] == "FAIL"
    assert result["actual_calls"] == [lookup("CNC-002")]
    assert result["response"] == "Answer"
    assert result["scenario"]["expected_facts"]
    assert result["scenario"]["behavioral_constraints"]
    assert result["facts_status"] == result["constraints_status"] == "REQUIRES_REVIEW"
    assert result["metrics"]["duration_ms"] >= 0
    assert result["metrics"]["output_tokens"] == 4
    assert result["metrics"]["tool_requests"] == 1
    assert result["metrics"]["invocations"] == 2


def test_all_continues_after_failed_scenario(tmp_path: Path) -> None:
    path = tmp_path / "all.json"
    scenarios = load_scenarios()
    with (
        patch("nexora_tool_calling.evaluate.load_config", return_value=BedrockConfig()),
        patch("nexora_tool_calling.evaluate.BedrockClient") as client,
    ):
        client.return_value.converse.side_effect = [
            reply() | {"stopReason": "max_tokens"},
            *[reply() for _ in scenarios[1:]],
            *[reply() for s in scenarios for prompt in s.conversation_setup if prompt != "/reset"],
        ]
        assert main(["--all", "--output", str(path)]) == 1
    report = json.loads(path.read_text(encoding="utf-8"))
    assert [r["scenario"]["id"] for r in report["results"]] == [s.id for s in scenarios]
    assert report["results"][0]["failure_stage"] == "execution"
    assert report["results"][0]["metrics"]["error_code"] == "MAX_TOKENS"
    assert report["results"][-1]["response"] == "Answer"
    assert report["summary"]["agent_failures"] == 1
    assert report["summary"]["tool_selection_pass_rate"] == 3 / len(scenarios)
