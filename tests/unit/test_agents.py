import json

import pytest

from taxieta.agents.data_quality import build_data_quality_graph
from taxieta.agents.lifecycle import build_lifecycle_graph
from taxieta.agents.llm import extract_json, get_chat_model, structured_call
from taxieta.agents.retrieval import DocIndex, chunk_markdown
from taxieta.agents.schemas import RetrainDecision
from taxieta.config import get_settings

NO = '{"retrain": false, "risk_level": "low", "suspected_causes": [], "rationale": "All PSI < 0.1."}'
YES = '{"retrain": true, "risk_level": "high", "suspected_causes": ["duration_min shift"], "rationale": "PSI 0.34."}'


def _write_drift(month, **overrides):
    d = {
        "psi": {"duration_min": 0.01},
        "schema_changes": {"missing": [], "new": [], "optional_present": []},
        "reasons": [],
        "retrain_recommended": False,
        "performance": None,
    } | overrides
    p = get_settings().reports_dir / "drift"
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{month}.json").write_text(json.dumps(d))


def test_extract_json_from_fenced_prose():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}


def test_structured_call_retries_then_succeeds():
    llm = get_chat_model(fake_responses=["I think we should retrain.", YES])
    d = structured_call(llm, "sys", "user", RetrainDecision, retries=1)
    assert d.retrain and d.risk_level == "high"


def test_structured_call_gives_up():
    llm = get_chat_model(fake_responses=["nope", "still nope"])
    with pytest.raises(RuntimeError):
        structured_call(llm, "sys", "user", RetrainDecision, retries=1)


def _graph(llm_responses, comparison=None):
    calls = {"train": 0, "pr": 0}

    def train_fn(trigger, month=None):
        calls["train"] += 1
        return {"run_id": "r1", "model_version": "2"}

    def compare_fn(month):
        return comparison or {
            "champion": {"version": "1", "mae": 6.0},
            "challenger": {"version": "2", "mae": 5.5},
            "relative_mae_improvement": 0.083,
            "recommend_promotion": True,
        }

    def pr_fn(version, card, title):
        calls["pr"] += 1
        return {"dry_run": True, "version": version}

    g = build_lifecycle_graph(
        llm=get_chat_model(fake_responses=llm_responses), train_fn=train_fn, compare_fn=compare_fn, pr_fn=pr_fn
    )
    return g, calls


def test_stable_month_no_action():
    _write_drift("2024-06")
    g, calls = _graph([NO])
    out = g.invoke({"month": "2024-06"})
    assert out["outcome"] == "no_retrain" and calls == {"train": 0, "pr": 0}


def test_drift_leads_to_promotion_pr():
    _write_drift("2024-09", psi={"duration_min": 0.34}, retrain_recommended=True)
    g, calls = _graph([YES, "## Model card"])
    out = g.invoke({"month": "2024-09"})
    assert out["outcome"] == "promotion_proposed"
    assert calls == {"train": 1, "pr": 1}
    assert out["model_card"].startswith("## Model card")


def test_guardrail_overrides_llm_on_schema_change():
    _write_drift("2025-01", reasons=["new optional columns appeared: ['cbd_congestion_fee']"])
    g, calls = _graph([NO, "card"])
    out = g.invoke({"month": "2025-01"})
    assert out["decision"]["retrain"] is True
    assert "schema change" in out["guardrail_override"]
    assert calls["train"] == 1


def test_worse_challenger_is_not_promoted():
    _write_drift("2024-09", retrain_recommended=True)
    worse = {
        "champion": {"version": "1", "mae": 6.0},
        "challenger": {"version": "2", "mae": 6.5},
        "recommend_promotion": False,
    }
    g, calls = _graph([YES], comparison=worse)
    out = g.invoke({"month": "2024-09"})
    assert out["outcome"] == "retrained_not_promoted" and calls["pr"] == 0


def test_llm_failure_falls_back_to_rules():
    _write_drift("2024-10", retrain_recommended=True)
    g, calls = _graph(["garbage", "more garbage", "card"])
    out = g.invoke({"month": "2024-10"})
    assert out["decision"]["retrain"] is True and "fell back" in out["decision"]["rationale"]


def test_missing_report_is_handled():
    g, calls = _graph([NO])
    assert g.invoke({"month": "1999-01"})["outcome"] == "no_report"


def test_data_quality_guardrail_blocks_training_on_missing_columns():
    p = get_settings().reports_dir / "data_quality"
    p.mkdir(parents=True, exist_ok=True)
    (p / "2025-03.json").write_text(json.dumps({"schema": {"missing": ["passenger_count"]}, "cleaning": {}}))
    resp = (
        '{"category": "upstream_schema_change", "root_cause": "column renamed", '
        '"proposed_rule": null, "risk": "high", "block_training": false}'
    )
    out = build_data_quality_graph(get_chat_model(fake_responses=[resp])).invoke({"month": "2025-03"})
    assert out["triage"]["block_training"] is True


def test_retrieval_finds_relevant_chunk():
    chunks = chunk_markdown("# Serving\nTF Serving runs as a sidecar.\n# Drift\nPSI above 0.25 is major.", "x.md")
    idx = DocIndex(chunks)
    assert idx.search("what PSI value counts as major drift")[0]["heading"] == "Drift"
