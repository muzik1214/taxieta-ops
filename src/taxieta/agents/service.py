"""Agent service (FastAPI). Airflow, Alertmanager and people call it; it runs the graphs.

Every graph run is traced in MLflow (LangChain/LangGraph autologging): prompts,
tool calls, outputs and latency are inspectable in the MLflow UI next to the model runs.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from taxieta.config import get_settings

log = logging.getLogger("taxieta.agents")


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        import mlflow

        mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
        mlflow.set_experiment("taxieta-agents")
        mlflow.langchain.autolog()
    except Exception:  # noqa: BLE001 - tracing is best effort
        log.warning("MLflow tracing disabled")
    yield


app = FastAPI(title="TaxiETA agents", lifespan=lifespan)


class MonthEvent(BaseModel):
    month: str
    report_path: str | None = None


class Alert(BaseModel):
    status: str = "firing"
    alerts: list[dict] = []


class Question(BaseModel):
    question: str


@app.post("/events/drift")
def on_drift(ev: MonthEvent) -> dict:
    from taxieta.agents.lifecycle import run_lifecycle

    s = run_lifecycle(ev.month)
    return {
        "agent_available": True,
        "outcome": s.get("outcome"),
        "decision": s.get("decision"),
        "guardrail_override": s.get("guardrail_override"),
        "pr": s.get("pr"),
    }


@app.post("/events/data-quality")
def on_data_quality(ev: MonthEvent) -> dict:
    from taxieta.agents.data_quality import build_data_quality_graph

    return build_data_quality_graph().invoke({"month": ev.month})["triage"]


@app.post("/alerts")
def on_alert(alert: Alert) -> dict:
    from taxieta.agents.incident import build_incident_graph

    s = build_incident_graph().invoke({"alert": alert.model_dump()})
    return {"diagnosis": s["diagnosis"], "action": s["action"]}


@app.post("/chat")
def chat(q: Question) -> dict:
    from taxieta.agents.copilot import ask

    return {"answer": ask(q.question)}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm_provider": get_settings().llm_provider, "dry_run": get_settings().agent_dry_run}
