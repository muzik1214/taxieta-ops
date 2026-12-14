"""Post-deploy smoke test: health, readiness, one real prediction within latency budget."""

import argparse
import sys
import time

import requests

TRIP = {
    "pickup_datetime": "2024-01-15T08:30:00",
    "pu_location_id": 132,
    "do_location_id": 161,
    "trip_distance": 17.2,
    "passenger_count": 1,
}

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--max-latency-ms", type=float, default=500)
url = ap.parse_args().url.rstrip("/")

for path in ("/health", "/ready"):
    r = requests.get(url + path, timeout=10)
    print(path, r.status_code, r.text)
    if r.status_code != 200:
        sys.exit(1)

t0 = time.perf_counter()
r = requests.post(url + "/predict", json={"trips": [TRIP]}, timeout=10)
ms = (time.perf_counter() - t0) * 1000
print("/predict", r.status_code, r.text, f"{ms:.0f} ms")
ok = (
    r.status_code == 200
    and 1 <= r.json()["predictions"][0]["duration_min"] <= 240
    and ms < ap.parse_args().max_latency_ms
)
sys.exit(0 if ok else 1)
