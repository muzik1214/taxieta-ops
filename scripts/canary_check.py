"""Fail the promotion if the canary's error rate or p95 latency is worse than the stable release."""

import argparse
import sys
import time

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--prometheus", required=True)
ap.add_argument("--minutes", type=int, default=15)
a = ap.parse_args()

Q = {
    "error_rate": 'sum(rate(taxieta_requests_total{{status="error",app_kubernetes_io_instance="{i}"}}[5m]))'
    ' / sum(rate(taxieta_requests_total{{app_kubernetes_io_instance="{i}"}}[5m]))',
    "p95": "histogram_quantile(0.95, sum(rate(taxieta_request_latency_seconds_bucket"
    '{{app_kubernetes_io_instance="{i}"}}[5m])) by (le))',
}


def q(expr: str) -> float:
    r = requests.get(f"{a.prometheus}/api/v1/query", params={"query": expr}, timeout=10).json()
    res = r["data"]["result"]
    return float(res[0]["value"][1]) if res else 0.0


deadline = time.time() + a.minutes * 60
while time.time() < deadline:
    stable = {k: q(v.format(i="taxieta-api")) for k, v in Q.items()}
    canary = {k: q(v.format(i="taxieta-api-canary")) for k, v in Q.items()}
    print(f"stable={stable} canary={canary}")
    if canary["error_rate"] > max(0.01, 2 * stable["error_rate"]) or canary["p95"] > 1.5 * max(stable["p95"], 0.05):
        print("canary unhealthy: aborting promotion")
        sys.exit(1)
    time.sleep(60)
print("canary healthy")
