import pytest

from nexora_tool_calling import main


def test_main_prints_banner(capsys: pytest.CaptureFixture[str]) -> None:
    main()

    assert capsys.readouterr().out == "Nexora Manufacturing — LLM & Tool Calling\n"
