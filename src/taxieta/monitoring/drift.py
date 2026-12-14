"""Monthly drift report: Evidently for the human-readable report, NumPy PSI for the decision.

Why both?
* Evidently gives per-column statistical tests (K-S, chi-square/Z) and a shareable
  HTML report that the ops copilot links to.
* Population Stability Index is a single, explainable number per feature that the
  lifecycle agent reasons about ("PSI 0.31 on zone_pair_te = major shift").
  Implemented with NumPy so the maths is visible and unit-tested.

Output: reports/drift/<month>.json (machine-readable, read by the agent) and .html.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from taxieta.config import get_settings, load_params

PSI_MINOR, PSI_MAJOR = 0.1, 0.25


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index over reference-quantile bins.

    PSI = sum((cur% - ref%) * ln(cur% / ref%)).  <0.1 stable, 0.1-0.25 minor, >0.25 major.
    """
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant feature: fall back to value equality
        edges = np.array([-np.inf, edges[0], np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, edges)[0] / len(reference) + eps
    cur_pct = np.histogram(current, edges)[0] / len(current) + eps
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def categorical_psi(reference: pd.Series, current: pd.Series, eps: float = 1e-4) -> float:
    ref = reference.value_counts(normalize=True)
    cur = current.value_counts(normalize=True)
    cats = ref.index.union(cur.index)
    r = ref.reindex(cats, fill_value=0).to_numpy() + eps
    c = cur.reindex(cats, fill_value=0).to_numpy() + eps
    return float(np.sum((c - r) * np.log(c / r)))


@dataclass
class DriftResult:
    reference_label: str
    current_label: str
    n_reference: int
    n_current: int
    psi: dict[str, float] = field(default_factory=dict)
    evidently_drifted_share: float | None = None
    evidently_drifted_columns: list[str] = field(default_factory=list)
    schema_changes: dict = field(default_factory=dict)
    retrain_recommended: bool = False
    reasons: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def compute_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    ref_label: str = "reference",
    cur_label: str = "current",
    sample: int = 50_000,
    html_path: Path | None = None,
    seed: int = 0,
) -> DriftResult:
    cfg = load_params()["monitoring"]
    ref = reference.sample(min(sample, len(reference)), random_state=seed)
    cur = current.sample(min(sample, len(current)), random_state=seed)
    res = DriftResult(ref_label, cur_label, len(reference), len(current))

    for c in numeric:
        res.psi[c] = round(psi(ref[c].to_numpy(), cur[c].to_numpy()), 4)
    for c in categorical:
        res.psi[c] = round(categorical_psi(ref[c].astype(str), cur[c].astype(str)), 4)

    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        cols = [*numeric, *categorical]
        snap = Report([DataDriftPreset()]).run(current_data=cur[cols], reference_data=ref[cols])
        for m in snap.dict()["metrics"]:
            if m["metric_name"].startswith("DriftedColumnsCount"):
                res.evidently_drifted_share = float(m["value"]["share"])
            elif m["metric_name"].startswith("ValueDrift"):
                # p-value methods drift when BELOW threshold; distance methods
                # (Wasserstein, Jensen-Shannon, used for large samples) when AT/ABOVE it.
                method, thr, val = m["config"]["method"], m["config"]["threshold"], m["value"]
                drifted = val < thr if "p_value" in method else val >= thr
                if drifted:
                    res.evidently_drifted_columns.append(m["config"]["column"])
        if html_path:
            html_path.parent.mkdir(parents=True, exist_ok=True)
            snap.save_html(str(html_path))
    except ImportError:  # evidently is an optional extra
        pass

    major = sorted(k for k, v in res.psi.items() if v >= PSI_MAJOR)
    if major:
        res.reasons.append(f"major PSI shift (>= {PSI_MAJOR}) in: {', '.join(major)}")
    share = len(major) / max(len(res.psi), 1)
    if share >= cfg["drift_share_threshold"] or (res.evidently_drifted_share or 0) >= cfg["drift_share_threshold"]:
        res.reasons.append("drifted share above threshold")
    res.retrain_recommended = bool(major) or "drifted share above threshold" in res.reasons
    return res


def performance_check(
    model, reference: pd.DataFrame, current: pd.DataFrame, target: str = "duration_min"
) -> dict[str, float]:
    """Champion MAE on last month vs this month, once actual durations are known."""
    from taxieta.models.evaluate import regression_metrics

    ref_mae = regression_metrics(reference[target], model.predict(reference.drop(columns=[target])))["mae"]
    cur_mae = regression_metrics(current[target], model.predict(current.drop(columns=[target])))["mae"]
    return {"reference_mae": ref_mae, "current_mae": cur_mae, "relative_change": (cur_mae - ref_mae) / ref_mae}


def main() -> None:
    from taxieta.data.clean import clean_trips
    from taxieta.data.schemas import schema_diff
    from taxieta.data.synthetic import make_trips, zone_table
    from taxieta.features import FeatureBuilder

    ap = argparse.ArgumentParser(description="Monthly drift report")
    ap.add_argument("--reference-month", required=True)
    ap.add_argument("--current-month", required=True)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--features", type=Path, default=get_settings().artifacts_dir / "serving" / "features.json")
    ap.add_argument("--out-dir", type=Path, default=get_settings().reports_dir / "drift")
    a = ap.parse_args()
    params = load_params()
    fcfg = params["features"]

    if a.synthetic:
        raw_ref = make_trips(60_000, a.reference_month, seed=1)
        raw_cur = make_trips(60_000, a.current_month, seed=2)
        fb = FeatureBuilder.load(a.features) if a.features.exists() else None
        zones = zone_table()
    else:
        bronze = get_settings().data_dir / "bronze"
        raw_ref = pd.read_parquet(bronze / f"yellow_tripdata_{a.reference_month}.parquet")
        raw_cur = pd.read_parquet(bronze / f"yellow_tripdata_{a.current_month}.parquet")
        fb = FeatureBuilder.load(a.features)
        zones = fb.zones
    ref, _ = clean_trips(raw_ref, a.reference_month, params)
    cur, _ = clean_trips(raw_cur, a.current_month, params)
    fb = fb or FeatureBuilder(zones).fit(ref)
    fr = fb.transform(ref).assign(duration_min=ref["duration_min"].to_numpy())
    fc = fb.transform(cur).assign(duration_min=cur["duration_min"].to_numpy())

    numeric = [c for c in fcfg["numeric"] if not c.startswith("month_")] + ["duration_min"]
    res = compute_drift(
        fr,
        fc,
        numeric,
        ["pu_borough", "do_borough", "vendor_id"],
        a.reference_month,
        a.current_month,
        html_path=a.out_dir / f"{a.current_month}.html",
    )
    res.schema_changes = schema_diff(list(raw_cur.columns))
    if res.schema_changes["optional_present"] and not schema_diff(list(raw_ref.columns))["optional_present"]:
        res.reasons.append(f"new optional columns appeared: {res.schema_changes['optional_present']}")
        res.retrain_recommended = True  # a policy change upstream: always re-validate the model
    if res.schema_changes["missing"]:
        res.reasons.append(f"expected columns missing: {res.schema_changes['missing']}")

    perf = None
    try:
        import mlflow

        mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
        champion = mlflow.pyfunc.load_model(f"models:/{params['registry']['model_name']}@champion")
        perf = performance_check(
            champion,
            ref.sample(min(20_000, len(ref)), random_state=0),
            cur.sample(min(20_000, len(cur)), random_state=0),
        )
        if perf["relative_change"] >= params["monitoring"]["mae_degradation_threshold"]:
            res.reasons.append(f"champion MAE degraded {perf['relative_change']:.1%}")
            res.retrain_recommended = True
    except Exception as exc:  # noqa: BLE001 - no registry reachable: drift-only report
        res.reasons.append(f"performance check skipped: {type(exc).__name__}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(res.to_json()) | {"performance": perf}
    (a.out_dir / f"{a.current_month}.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
