"""Feature engineering with pandas and NumPy.

`FeatureBuilder` is a fit/transform object:
* `fit` learns statistics only from the training window (zone-pair target means,
  global mean) - fitting on the holdout would leak the answer.
* `transform` is pure and row-independent, so the FastAPI service calls the exact
  same code for a single request that Airflow runs on millions of rows. One code
  path = no training/serving skew.
* `save`/`load` persist the learned state as JSON next to the model in MLflow.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from taxieta.features.geo import haversine_mi

AIRPORT_ZONES = {"1", "132", "138"}  # EWR, JFK, LaGuardia
_TWO_PI = 2 * np.pi


@lru_cache(maxsize=1)
def _holidays() -> np.ndarray:
    """US federal holidays 2009-2040 (the TLC data starts in 2009), computed once per process."""
    return USFederalHolidayCalendar().holidays("2009-01-01", "2040-12-31").to_numpy().astype("datetime64[D]")


def _cyclical(values: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    """Encode a periodic value so 23:00 and 00:00 end up close together."""
    angle = _TWO_PI * values / period
    return np.sin(angle).astype(np.float32), np.cos(angle).astype(np.float32)


@dataclass
class FeatureBuilder:
    zones: pd.DataFrame  # columns: LocationID, Borough, lat, lon
    smoothing: float = 50.0
    target: str = "duration_min"
    global_mean_: float | None = None
    pair_stats_: dict[str, float] = field(default_factory=dict)
    _maps: tuple[dict, dict, dict] | None = field(default=None, repr=False, compare=False)

    # ---------- fit ----------
    def fit(self, df: pd.DataFrame) -> FeatureBuilder:
        """Learn a smoothed (log-)duration mean per pickup->dropoff zone pair.

        smoothed = (n * pair_mean + m * global_mean) / (n + m)
        Rare pairs shrink toward the global mean instead of memorising 3 trips.
        """
        y = np.log1p(df[self.target].to_numpy(dtype=np.float64))
        pair = self._pair_key(df)
        self.global_mean_ = float(y.mean())
        stats = pd.DataFrame({"pair": pair, "y": y}).groupby("pair", sort=False)["y"].agg(["sum", "count"])
        m = self.smoothing
        smoothed = (stats["sum"] + m * self.global_mean_) / (stats["count"] + m)
        self.pair_stats_ = smoothed.round(5).to_dict()
        return self

    # ---------- transform ----------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build every feature as a NumPy array, then assemble one DataFrame at the end.

        Assigning 20 columns one by one into a DataFrame and recomputing the holiday
        calendar on every call cost ~18 ms for a single API request; precomputed
        lookups and a single DataFrame construction bring it to ~2 ms
        (docs/OPTIMIZATION.md, section 7).
        """
        if self.global_mean_ is None:
            raise RuntimeError("FeatureBuilder must be fit (or loaded) before transform")
        borough, lat, lon = self._zone_maps()
        ts = pd.to_datetime(df["pickup_datetime"])
        pu = df["pu_location_id"].astype(str).to_numpy()
        do = df["do_location_id"].astype(str).to_numpy()
        dist = df["trip_distance"].to_numpy(dtype=np.float64)

        def lookup(table: dict, keys: np.ndarray, default):
            return np.array([table.get(k, default) for k in keys])

        cd = haversine_mi(
            lookup(lat, pu, np.nan), lookup(lon, pu, np.nan), lookup(lat, do, np.nan), lookup(lon, do, np.nan)
        )
        minutes = ts.dt.hour.to_numpy() * 60 + ts.dt.minute.to_numpy()
        h = ts.dt.hour.to_numpy()
        dow = ts.dt.dayofweek.to_numpy()
        weekday = dow < 5
        hour_sin, hour_cos = _cyclical(minutes / 60, 24)
        dow_sin, dow_cos = _cyclical(dow, 7)
        month_sin, month_cos = _cyclical(ts.dt.month.to_numpy() - 1, 12)
        pair = np.char.add(np.char.add(pu.astype(str), "_"), do.astype(str))
        te = np.array([self.pair_stats_.get(k, self.global_mean_) for k in pair], dtype=np.float32)

        cols = {
            "pu_location_id": pu,
            "do_location_id": do,
            "vendor_id": df["vendor_id"].astype(str).to_numpy(),
            "pu_borough": lookup(borough, pu, "Unknown"),
            "do_borough": lookup(borough, do, "Unknown"),
            "trip_distance": dist.astype(np.float32),
            "log_trip_distance": np.log1p(dist).astype(np.float32),
            "centroid_distance_mi": np.nan_to_num(cd, nan=0.0).astype(np.float32),
            "passenger_count": df["passenger_count"].to_numpy(dtype=np.float32),
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "is_weekend": (~weekday).astype(np.float32),
            "is_rush_hour": (weekday & (((h >= 7) & (h <= 9)) | ((h >= 16) & (h <= 19)))).astype(np.float32),
            "is_holiday": np.isin(ts.to_numpy().astype("datetime64[D]"), _holidays()).astype(np.float32),
            "is_airport_trip": (np.isin(pu, list(AIRPORT_ZONES)) | np.isin(do, list(AIRPORT_ZONES))).astype(np.float32),
            "zone_pair_te": te,
        }
        return pd.DataFrame(cols, index=df.index)

    def _zone_maps(self) -> tuple[dict, dict, dict]:
        if self._maps is None:
            ids = self.zones["LocationID"].astype(str)
            self._maps = (
                dict(zip(ids, self.zones["Borough"], strict=True)),
                dict(zip(ids, self.zones["lat"].astype(float), strict=True)),
                dict(zip(ids, self.zones["lon"].astype(float), strict=True)),
            )
        return self._maps

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    # ---------- persistence ----------
    def save(self, path: str | Path) -> None:
        """One self-contained JSON file: learned stats + the zone reference table."""
        state = {
            "smoothing": self.smoothing,
            "target": self.target,
            "global_mean": self.global_mean_,
            "pair_stats": self.pair_stats_,
            "zones": self.zones[["LocationID", "Borough", "lat", "lon"]].to_dict(orient="list"),
        }
        Path(path).write_text(json.dumps(state))

    @classmethod
    def load(cls, path: str | Path) -> FeatureBuilder:
        state = json.loads(Path(path).read_text())
        zones = pd.DataFrame(state["zones"])
        fb = cls(zones=zones, smoothing=state["smoothing"], target=state["target"])
        fb.global_mean_, fb.pair_stats_ = state["global_mean"], state["pair_stats"]
        return fb

    # ---------- helpers ----------
    @staticmethod
    def _pair_key(df: pd.DataFrame) -> pd.Series:
        return df["pu_location_id"].astype(str) + "_" + df["do_location_id"].astype(str)
