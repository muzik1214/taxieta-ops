"""Data-quality agent: explains why a month failed validation and proposes a fix."""

from __future__ import annotations

import json
from typing import Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from taxieta.agents import tools
from taxieta.agents.llm import get_chat_model, structured_call
from taxieta.agents.prompts import load_prompt
from taxieta.agents.schemas import DataQualityTriage


class DQState(TypedDict, total=False):
    month: str
    report: dict[str, Any]
    triage: dict[str, Any]


def build_data_quality_graph(llm: BaseChatModel | None = None):
    llm = llm or get_chat_model()

    def load(state: DQState) -> DQState:
        return {"report": tools.read_data_quality_report.invoke({"month": state["month"]})}

    def triage(state: DQState) -> DQState:
        r = state["report"]
        if "error" in r:
            return {
                "triage": {
                    "category": "pipeline_bug",
                    "root_cause": r["error"],
                    "risk": "high",
                    "block_training": True,
                    "proposed_rule": None,
                }
            }
        t = structured_call(llm, load_prompt("data_quality"), "Report:\n" + json.dumps(r, indent=1), DataQualityTriage)
        out = t.model_dump()
        out["block_training"] = out["block_training"] or bool(r.get("schema", {}).get("missing"))  # guardrail
        return {"triage": out}

    g = StateGraph(DQState)
    g.add_node("load", load)
    g.add_node("triage", triage)
    g.add_edge(START, "load")
    g.add_edge("load", "triage")
    g.add_edge("triage", END)
    return g.compile()
