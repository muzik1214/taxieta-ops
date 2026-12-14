"""Offline evaluation of the lifecycle agent's judgement against labelled cases.

Each case is a drift report + champion summary with the decision an experienced
engineer would make. The eval scores:
  * decision accuracy (retrain yes/no)
  * grounding: every feature the rationale names must exist in the report
  * validity: output parsed into the schema without the fallback path

Run with a real model (needs HF_TOKEN):  python -m taxieta.agents.evals
CI runs it on a schedule and on prompt changes; results are logged to MLflow, so a
prompt or model change that lowers accuracy is visible before it ships.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from taxieta.agents.llm import get_chat_model, structured_call
from taxieta.agents.prompts import load_prompt
from taxieta.agents.schemas import RetrainDecision

CASES = Path(__file__).resolve().parents[3] / "tests" / "agent_evals" / "lifecycle_cases.json"
FEATURE_RE = re.compile(r"\b([a-z]+(?:_[a-z0-9]+)+)\b")


def run(llm=None, cases_path: Path = CASES) -> dict:
    llm = llm or get_chat_model()
    cases = json.loads(cases_path.read_text())
    rows = []
    for case in cases:
        ok_parse, d = True, None
        try:
            d = structured_call(
                llm,
                load_prompt("lifecycle_decision"),
                "Evidence:\n" + json.dumps(case["evidence"], indent=1),
                RetrainDecision,
            )
        except RuntimeError:
            ok_parse = False
        known = set(case["evidence"]["drift"].get("psi", {})) | {"duration_min", "cbd_congestion_fee"}
        named = set(FEATURE_RE.findall(d.rationale)) if d else set()
        ungrounded = sorted(n for n in named if n not in known and n.count("_") >= 1 and n in _FEATURE_VOCAB)
        rows.append(
            {
                "id": case["id"],
                "expected": case["expected_retrain"],
                "got": d.retrain if d else None,
                "parsed": ok_parse,
                "ungrounded_features": ungrounded,
            }
        )
    n = len(rows)
    summary = {
        "n_cases": n,
        "decision_accuracy": sum(r["got"] == r["expected"] for r in rows) / n,
        "parse_rate": sum(r["parsed"] for r in rows) / n,
        "grounding_rate": sum(not r["ungrounded_features"] for r in rows) / n,
        "cases": rows,
    }
    return summary


_FEATURE_VOCAB = {
    "trip_distance",
    "log_trip_distance",
    "centroid_distance_mi",
    "passenger_count",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_rush_hour",
    "is_holiday",
    "is_airport_trip",
    "zone_pair_te",
    "duration_min",
    "pu_borough",
    "do_borough",
    "vendor_id",
    "pu_location_id",
    "do_location_id",
    "fare_amount",
    "cbd_congestion_fee",
}

if __name__ == "__main__":
    import mlflow

    from taxieta.config import get_settings

    result = run()
    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment("taxieta-agent-evals")
    with mlflow.start_run(run_name=f"lifecycle-eval-{get_settings().llm_model}"):
        mlflow.log_params({"llm_provider": get_settings().llm_provider, "llm_model": get_settings().llm_model})
        mlflow.log_metrics({k: v for k, v in result.items() if isinstance(v, float)})
        mlflow.log_dict(result, "eval_results.json")
    print(json.dumps(result, indent=2))
