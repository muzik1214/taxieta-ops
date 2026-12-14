"""Incident responder: alert in, diagnosis and (maybe) a rollback PR out."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from taxieta.agents import tools
from taxieta.agents.llm import get_chat_model, structured_call
from taxieta.agents.prompts import load_prompt
from taxieta.agents.schemas import IncidentDiagnosis

QUERIES = {
    "error_rate": 'sum(rate(taxieta_requests_total{status="error"}[10m])) / sum(rate(taxieta_requests_total[10m]))',
    "p95_latency_s": "histogram_quantile(0.95, sum(rate(taxieta_request_latency_seconds_bucket[10m])) by (le))",
    "median_prediction_min": "histogram_quantile(0.5, sum(rate(taxieta_predicted_minutes_bucket[30m])) by (le))",
    "pod_restarts_1h": 'sum(increase(kube_pod_container_status_restarts_total{namespace="taxieta"}[1h]))',
}


class IncidentState(TypedDict, total=False):
    alert: dict[str, Any]
    context: dict[str, Any]
    diagnosis: dict[str, Any]
    action: dict[str, Any]


def build_incident_graph(llm: BaseChatModel | None = None, rollback_fn=None):
    llm = llm or get_chat_model()
    rollback_fn = rollback_fn or tools.open_rollback_pr

    def gather(state: IncidentState) -> IncidentState:
        release = Path(__file__).resolve().parents[3] / "deploy" / "model-release.yaml"
        ctx = {k: tools.query_prometheus.invoke({"promql": q}) for k, q in QUERIES.items()}
        ctx["model_release"] = release.read_text() if release.exists() else "unknown"
        ctx["champion"] = tools.get_model_summary.invoke({"alias": "champion"})
        return {"context": ctx}

    def diagnose(state: IncidentState) -> IncidentState:
        d = structured_call(
            llm,
            load_prompt("incident"),
            json.dumps({"alert": state["alert"], "context": state["context"]}, default=str),
            IncidentDiagnosis,
        )
        return {"diagnosis": d.model_dump()}

    def act(state: IncidentState) -> IncidentState:
        d = state["diagnosis"]
        if d["rollback"] and d["likely_cause"] == "model":
            return {"action": rollback_fn(d["explanation"])}
        return {"action": {"rollback": False}}

    g = StateGraph(IncidentState)
    for n, f in [("gather", gather), ("diagnose", diagnose), ("act", act)]:
        g.add_node(n, f)
    g.add_edge(START, "gather")
    g.add_edge("gather", "diagnose")
    g.add_edge("diagnose", "act")
    g.add_edge("act", END)
    return g.compile()
