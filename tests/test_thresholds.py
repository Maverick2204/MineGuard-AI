import json

import pytest
from pydantic import ValidationError

from app.tools.thresholds import check_thresholds, evaluate, load_rules


def test_every_rule_cites_a_source_document() -> None:
    for gas, cfg in load_rules().items():
        for rule in cfg["rules"]:
            assert rule["source"]["doc"], gas
            assert rule["requirement"], gas


@pytest.mark.parametrize(
    ("gas", "value", "status"),
    [
        ("CH4", 0.3, "ok"),
        ("CH4", 0.75, "ok"),  # limits are "must not exceed": equal is still compliant
        ("CH4", 0.78, "warning"),
        ("CH4", 0.9, "warning"),
        ("CH4", 1.3, "exceeds"),
        ("CO2", 4999, "ok"),
        ("CO2", 5200, "exceeds"),
        ("O2", 20.9, "ok"),
        ("O2", 18.5, "exceeds"),  # oxygen is hazardous BELOW its limit
        ("CO", 40, "ok"),
        ("CO", 60, "exceeds"),
        ("H2S", 12, "exceeds"),
    ],
)
def test_status(gas: str, value: float, status: str) -> None:
    assert evaluate(gas, value)["status"] == status


def test_ch4_over_limit_triggers_all_tiers_with_power_cut_off() -> None:
    result = evaluate("CH4", 1.4)
    assert [r["value"] for r in result["triggered_rules"]] == [0.75, 0.8, 1.25]
    assert "cut off" in result["triggered_rules"][-1]["requirement"]
    assert result["triggered_rules"][-1]["source"]["page"] == 93


def test_tool_returns_json_and_page_citations() -> None:
    msg = check_thresholds.invoke(
        {"type": "tool_call", "id": "1", "name": "check_thresholds", "args": {"gas": "CO2", "value": 6000}}
    )
    assert json.loads(msg.content)["status"] == "exceeds"
    assert msg.artifact[0]["source"] == "coal_mines_regulations_2017.pdf"
    assert msg.artifact[0]["page"] == 86


@pytest.mark.parametrize("args", [{"gas": "XYZ", "value": 1.0}, {"gas": "CH4", "value": -1}])
def test_tool_rejects_bad_input(args: dict) -> None:
    with pytest.raises(ValidationError):
        check_thresholds.invoke(args)
