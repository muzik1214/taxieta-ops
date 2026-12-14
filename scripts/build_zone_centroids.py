"""One-off: TLC taxi-zone shapefile -> data/reference/zones.csv (LocationID, Borough, lat, lon).

Needs geopandas (not a runtime dependency):  pip install geopandas
    python scripts/build_zone_centroids.py --shapefile taxi_zones.zip --lookup taxi_zone_lookup.csv
"""

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--shapefile", required=True)
ap.add_argument("--lookup", required=True)
ap.add_argument("--out", default="data/reference/zones.csv")
a = ap.parse_args()

zones = gpd.read_file(a.shapefile)
# The shapefile is in NY State Plane (feet): compute centroids there, then convert to lat/lon.
cent = zones.set_geometry(zones.geometry.centroid).to_crs(4326)
out = pd.DataFrame({"LocationID": zones["LocationID"].astype(int), "lat": cent.geometry.y, "lon": cent.geometry.x})
lookup = pd.read_csv(a.lookup)[["LocationID", "Borough"]]
out = lookup.merge(out, on="LocationID", how="left").dropna(subset=["lat"])
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(a.out, index=False)
print(f"wrote {len(out)} zones to {a.out}")
