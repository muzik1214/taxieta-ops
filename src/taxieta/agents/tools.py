"""The agents' tools: typed, allow-listed functions. Agents never get a shell or kubectl.

Read tools are safe to call any time. Write tools are limited to two actions:
starting a training pipeline (cheap, reversible) and opening a pull request
(a proposal a human must approve). Nothing here can change production directly.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from langchain_core.tools import tool

from taxieta.config import get_settings, load_params

log = logging.getLogger(__name__)


# ----------------------------- read tools -----------------------------
@tool
def read_drift_report(month: str) -> dict:
    """Return the drift report for a month (YYYY-MM).

    Includes PSI per feature, Evidently results, schema changes and the champion's MAE change.
    """
    path = get_settings().reports_dir / "drift" / f"{month}.json"
    if not path.exists():
        return {"error": f"no drift report for {month}"}
    return json.loads(path.read_text())


@tool
def read_data_quality_report(month: str) -> dict:
    """Return the data-quality report for a month (YYYY-MM).

    Includes contract errors, the schema diff and rows dropped per cleaning rule.
    """
    path = get_settings().reports_dir / "data_quality" / f"{month}.json"
    if not path.exists():
        return {"error": f"no data-quality report for {month}"}
    return json.loads(path.read_text())


@tool
def get_model_summary(alias: str = "champion") -> dict:
    """Return version, run id and holdout metrics of the model with this alias.

    Valid aliases: champion, challenger, previous.
    """
    from taxieta.registry import get_alias_version, model_summary

    version = get_alias_version(alias)
    if version is None:
        return {"error": f"no model with alias {alias}"}
    s = model_summary(version)
    keep = {k: round(v, 4) for k, v in s["metrics"].items() if k.startswith(("holdout_", "baseline_mae"))}
    return {
        "alias": alias,
        "version": version,
        "run_id": s["run_id"],
        "metrics": keep,
        "trigger": s["tags"].get("trigger", "manual"),
    }


@tool
def query_prometheus(promql: str) -> dict:
    """Run a read-only PromQL instant query, e.g. 'rate(taxieta_requests_total[5m])'."""
    try:
        r = requests.get(f"{get_settings().prometheus_url}/api/v1/query", params={"query": promql}, timeout=10)
        r.raise_for_status()
        return r.json()["data"]
    except requests.RequestException as exc:
        return {"error": f"prometheus unavailable: {type(exc).__name__}"}


@tool
def search_docs(query: str, k: int = 4) -> list[dict]:
    """Search the docs, runbooks and model cards. Returns the best matching passages and their file."""
    from taxieta.agents.retrieval import get_index

    return get_index().search(query, k=k)


# ----------------------------- action tools -----------------------------
def _window(month: str, n: int) -> list[str]:
    end = pd.Period(month, freq="M")
    return [str(end - k) for k in range(n - 1, -1, -1)]


def trigger_training(trigger: str, month: str | None = None) -> dict[str, Any]:
    """Start the training pipeline. Local backend trains in-process; kfp backend submits a Kubeflow run."""
    s = get_settings()
    if s.training_backend == "kfp":
        import kfp

        pkg = Path(__file__).resolve().parents[3] / "pipelines" / "kubeflow" / "taxieta_training.yaml"
        run = kfp.Client(host=s.kfp_host).create_run_from_pipeline_package(
            str(pkg), arguments={"trigger": trigger}, experiment_name="taxieta"
        )
        return {"backend": "kfp", "run_id": run.run_id, "status": "submitted"}

    from taxieta.models.train import run_training
    from taxieta.registry import register_challenger

    silver = s.data_dir / "silver"
    synthetic = len(list(silver.glob("*.parquet"))) < 2 if silver.exists() else True
    out = run_training(
        silver_dir=s.data_dir / "silver",
        synthetic=synthetic,
        register=False,
        tags={"trigger": trigger},
        epochs=int(os.environ.get("TAXIETA_AGENT_EPOCHS", "0")) or None,
        # Offline demo: retrain on the 7 synthetic months ending at the drift month (newest = holdout).
        synthetic_months=_window(month, 7) if (synthetic and month) else None,
    )
    if out["beats_baseline"]:
        out["model_version"] = register_challenger(out["model_uri"], out["run_id"])
    return {"backend": "local", "status": "finished", **out}


def compare_champion_challenger(month: str | None = None) -> dict[str, Any]:
    """Score champion and challenger on the same, most recent clean data."""

    from taxieta.data.clean import clean_trips
    from taxieta.data.synthetic import make_trips
    from taxieta.registry import compare_on_frame

    silver = get_settings().data_dir / "silver"
    files = sorted(silver.glob("*.parquet")) if silver.exists() else []
    if month and (silver / f"yellow_tripdata_{month}.parquet").exists():
        frame = pd.read_parquet(silver / f"yellow_tripdata_{month}.parquet")
    elif files:
        frame = pd.read_parquet(files[-1])
    else:
        m = month or "2025-01"
        frame, _ = clean_trips(make_trips(20_000, m, seed=7), m)
    return compare_on_frame(frame.sample(min(len(frame), 50_000), random_state=0))


def open_promotion_pr(version: str, model_card_md: str, title: str) -> dict[str, Any]:
    """Propose promoting `version` by editing deploy/model-release.yaml in a PR. Dry-run unless enabled."""
    s = get_settings()
    reg = load_params()["registry"]
    release = (
        f"# Proposed by the lifecycle agent. Merge after review to promote.\n"
        f'model_name: {reg["model_name"]}\nchampion_version: "{version}"\ncanary_weight: 10\n'
    )
    card_path = f"docs/model_cards/v{version}.md"
    if s.agent_dry_run or not os.environ.get("GITHUB_TOKEN"):
        out = get_settings().reports_dir / "agent_prs"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"promote-v{version}.md").write_text(f"# {title}\n\n{model_card_md}\n\n---\n```yaml\n{release}```\n")
        return {
            "dry_run": True,
            "would_change": ["deploy/model-release.yaml", card_path],
            "preview": str(out / f"promote-v{version}.md"),
        }

    api = f"https://api.github.com/repos/{s.github_repo}"
    hdr = {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json"}
    base_sha = requests.get(f"{api}/git/ref/heads/main", headers=hdr, timeout=20).json()["object"]["sha"]
    branch = f"agent/promote-v{version}-{int(time.time())}"
    requests.post(
        f"{api}/git/refs", headers=hdr, json={"ref": f"refs/heads/{branch}", "sha": base_sha}, timeout=20
    ).raise_for_status()

    def put(path: str, content: str, msg: str) -> None:
        cur = requests.get(f"{api}/contents/{path}", headers=hdr, params={"ref": branch}, timeout=20)
        body = {"message": msg, "branch": branch, "content": base64.b64encode(content.encode()).decode()}
        if cur.status_code == 200:
            body["sha"] = cur.json()["sha"]
        requests.put(f"{api}/contents/{path}", headers=hdr, json=body, timeout=20).raise_for_status()

    put("deploy/model-release.yaml", release, f"Promote {reg['model_name']} v{version}")
    put(card_path, model_card_md, f"Add model card for v{version}")
    pr = requests.post(
        f"{api}/pulls",
        headers=hdr,
        timeout=20,
        json={
            "title": title,
            "head": branch,
            "base": "main",
            "body": model_card_md + "\n\n---\n_Opened by the TaxiETA lifecycle agent. Merging triggers the gated "
            "`prod` deployment._",
        },
    )
    pr.raise_for_status()
    return {"dry_run": False, "pr_url": pr.json()["html_url"], "branch": branch}


def open_rollback_pr(reason: str) -> dict[str, Any]:
    from taxieta.registry import get_alias_version

    prev = get_alias_version("previous")
    if prev is None:
        return {"error": "no previous champion to roll back to"}
    return open_promotion_pr(prev, f"## Rollback\n\n{reason}\n", f"Rollback champion to v{prev}")


READ_TOOLS = [read_drift_report, read_data_quality_report, get_model_summary, query_prometheus, search_docs]
