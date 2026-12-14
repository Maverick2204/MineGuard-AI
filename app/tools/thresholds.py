"""check_thresholds: deterministic gas-limit rules from config/thresholds.yaml (no LLM)."""

import json
from functools import lru_cache
from typing import Any, Literal

import yaml
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.config import get_settings

Gas = Literal["CH4", "CO", "CO2", "O2", "H2S"]


@lru_cache
def load_rules() -> dict[str, dict[str, Any]]:
    """Parsed thresholds config, keyed by gas."""
    rules: dict[str, dict[str, Any]] = yaml.safe_load(get_settings().thresholds_file.read_text())
    return rules


def evaluate(gas: str, value: float) -> dict[str, Any]:
    """Return status ('ok' | 'warning' | 'exceeds'), every rule that fired, and the full rule set."""
    cfg = load_rules()[gas]
    below = cfg.get("direction") == "below"
    fired = [r for r in cfg["rules"] if (value < r["value"] if below else value > r["value"])]
    status = "ok"
    for r in fired:
        if r["status"] == "exceeds" or status == "ok":
            status = r["status"]
    return {
        "gas": gas,
        "value": value,
        "unit": cfg["unit"],
        "status": status,
        "triggered_rules": fired,
        "all_limits": [{"value": r["value"], "status": r["status"], "source": r["source"]} for r in cfg["rules"]],
    }


class ThresholdInput(BaseModel):
    """Arguments of check_thresholds."""

    gas: Gas = Field(description="Gas code: CH4, CO, CO2, O2 or H2S")
    value: float = Field(
        ge=0, le=1_000_000, description="Concentration in the gas's unit: CH4/O2 in %vol, CO/CO2/H2S in ppm"
    )


def citations_for(result: dict[str, Any]) -> list[dict[str, Any]]:
    """One document citation per limit that was triggered (or every limit, if none was)."""
    rules = result["triggered_rules"] or load_rules()[result["gas"]]["rules"]
    return [
        {
            "type": "document",
            "source": r["source"]["doc"],
            "page": r["source"]["page"],
            "clause": r["source"]["clause"],
            "snippet": r["requirement"],
        }
        for r in rules
    ]


@tool(args_schema=ThresholdInput, response_format="content_and_artifact")
def check_thresholds(gas: Gas, value: float) -> tuple[str, list[dict[str, Any]]]:
    """Check a gas concentration against the regulatory limits (CH4 and O2 in %vol; CO, CO2, H2S in ppm).

    Returns the status (ok / warning / exceeds), the rules that were triggered with the action
    the regulation requires, and the cited source document and page for each limit.
    """
    result = evaluate(gas, value)
    return json.dumps(result), citations_for(result)
