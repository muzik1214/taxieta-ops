"""Lifecycle agent (LangGraph): drift report in, retrain + promotion PR (or a reasoned "no") out.

                      +--> no_action ----------------------------------------------+
 gather_evidence --> decide_retrain                                                 +--> END
                      +--> train --> compare --> write_model_card --> propose_promotion

Design choices
* Workflow graph, not a free-form ReAct loop: evidence gathering and actions are
  deterministic nodes; the LLM is used where judgement is needed (decide, explain).
  This is far more reliable with open models and easy to test and evaluate.
* Hard guardrails sit around the LLM: a schema change or >=10% MAE degradation
  always retrains (the LLM cannot talk the system out of it), and promotion requires
  the challenger to beat the champion by the configured margin, whatever the LLM says.
* The only outward action is a pull request. A human approves production.
"""

from __future__ import annotations

import json
import logging
from typing import Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from taxieta.agents import tools
from taxieta.agents.llm import get_chat_model, structured_call
from taxieta.agents.prompts import load_prompt
from taxieta.agents.schemas import RetrainDecision
from taxieta.config import load_params

log = logging.getLogger(__name__)


class LifecycleState(TypedDict, total=False):
    month: str
    drift: dict[str, Any]
    champion: dict[str, Any]
    decision: dict[str, Any]
    guardrail_override: str | None
    training: dict[str, Any]
    comparison: dict[str, Any]
    model_card: str
    pr: dict[str, Any]
    outcome: str


def _hard_rules(drift: dict) -> str | None:
    schema_missing = drift.get("schema_changes", {}).get("missing")
    if schema_missing or any("new optional columns" in r for r in drift.get("reasons", [])):
        return "upstream schema change"
    perf = drift.get("performance") or {}
    thr = load_params()["monitoring"]["mae_degradation_threshold"]
    if perf.get("relative_change", 0) >= thr:
        return f"champion MAE degraded {perf['relative_change']:.1%} (threshold {thr:.0%})"
    return None


def build_lifecycle_graph(llm: BaseChatModel | None = None, train_fn=None, compare_fn=None, pr_fn=None):
    llm = llm or get_chat_model()
    train_fn = train_fn or tools.trigger_training
    compare_fn = compare_fn or tools.compare_champion_challenger
    pr_fn = pr_fn or tools.open_promotion_pr

    def gather_evidence(state: LifecycleState) -> LifecycleState:
        drift = tools.read_drift_report.invoke({"month": state["month"]})
        try:
            champion = tools.get_model_summary.invoke({"alias": "champion"})
        except Exception as exc:  # noqa: BLE001
            champion = {"error": str(exc)}
        return {"drift": drift, "champion": champion}

    def decide_retrain(state: LifecycleState) -> LifecycleState:
        drift = state["drift"]
        if "error" in drift:
            return {
                "decision": {
                    "retrain": False,
                    "rationale": drift["error"],
                    "risk_level": "low",
                    "suspected_causes": [],
                },
                "outcome": "no_report",
            }
        evidence = {"month": state["month"], "drift": drift, "champion": state["champion"]}
        hard = _hard_rules(drift)
        try:
            d = structured_call(
                llm,
                load_prompt("lifecycle_decision"),
                "Evidence:\n" + json.dumps(evidence, indent=1, default=str),
                RetrainDecision,
            )
            decision = d.model_dump()
        except RuntimeError as exc:
            decision = {
                "retrain": bool(drift.get("retrain_recommended")),
                "risk_level": "medium",
                "suspected_causes": drift.get("reasons", []),
                "rationale": f"LLM unavailable ({exc}); fell back to the rule-based recommendation.",
            }
        override = None
        if hard and not decision["retrain"]:
            override = f"guardrail forced retrain: {hard}"
            decision["retrain"] = True
        return {"decision": decision, "guardrail_override": override}

    def train(state: LifecycleState) -> LifecycleState:
        return {"training": train_fn(trigger=f"lifecycle-agent-{state['month']}", month=state["month"])}

    def compare(state: LifecycleState) -> LifecycleState:
        return {"comparison": compare_fn(state["month"])}

    def write_model_card(state: LifecycleState) -> LifecycleState:
        facts = {
            "month": state["month"],
            "why": state["decision"],
            "guardrail": state.get("guardrail_override"),
            "comparison": state["comparison"],
            "training_run": state["training"].get("run_id"),
        }
        msg = llm.invoke(
            [("system", load_prompt("model_card")), ("human", "Facts:\n" + json.dumps(facts, indent=1, default=str))]
        )
        return {"model_card": str(msg.content)}

    def propose_promotion(state: LifecycleState) -> LifecycleState:
        cmp_ = state["comparison"]
        version = cmp_.get("challenger", {}).get("version")
        if not cmp_.get("recommend_promotion") or not version:
            return {"outcome": "retrained_not_promoted", "pr": {}}
        pr = pr_fn(version, state["model_card"], f"Promote taxieta-duration v{version} ({state['month']} retrain)")
        return {"pr": pr, "outcome": "promotion_proposed"}

    def no_action(state: LifecycleState) -> LifecycleState:
        if state.get("outcome"):
            return {"outcome": state["outcome"]}
        return {"outcome": "retrained_not_promoted" if state.get("training") else "no_retrain"}

    g = StateGraph(LifecycleState)
    for name, fn in [
        ("gather_evidence", gather_evidence),
        ("decide_retrain", decide_retrain),
        ("train", train),
        ("compare", compare),
        ("write_model_card", write_model_card),
        ("propose_promotion", propose_promotion),
        ("no_action", no_action),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "gather_evidence")
    g.add_edge("gather_evidence", "decide_retrain")
    g.add_conditional_edges(
        "decide_retrain",
        lambda s: "train" if s["decision"]["retrain"] else "no_action",
        {"train": "train", "no_action": "no_action"},
    )
    g.add_edge("train", "compare")
    g.add_conditional_edges(
        "compare",
        lambda s: "write_model_card" if s["comparison"].get("recommend_promotion") else "no_action",
        {"write_model_card": "write_model_card", "no_action": "no_action"},
    )
    g.add_edge("write_model_card", "propose_promotion")
    g.add_edge("propose_promotion", END)
    g.add_edge("no_action", END)
    return g.compile()


def run_lifecycle(month: str, **kwargs) -> LifecycleState:
    return build_lifecycle_graph(**kwargs).invoke({"month": month})
