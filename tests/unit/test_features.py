import numpy as np
import pandas as pd
import pytest

from taxieta.config import load_params
from taxieta.features import FeatureBuilder
from taxieta.features.geo import haversine_mi


def test_haversine_known_distance():
    # JFK -> LaGuardia is ~10.7 miles great-circle.
    d = haversine_mi(40.6413, -73.7781, 40.7769, -73.8740)
    assert d == pytest.approx(10.7, abs=0.3)


def test_haversine_is_vectorised():
    a = np.full(1000, 40.7)
    assert haversine_mi(a, a - 33.7, a, a - 33.7).shape == (1000,)


def test_feature_columns_match_config(clean_frame, zones):
    feats = load_params()["features"]
    x = FeatureBuilder(zones).fit_transform(clean_frame)
    assert set(feats["categorical"] + feats["numeric"]) <= set(x.columns)
    assert not x[feats["numeric"]].isna().any().any()


def test_cyclical_hour_wraps_midnight(zones, clean_frame):
    fb = FeatureBuilder(zones).fit(clean_frame)
    rows = clean_frame.head(2).copy()
    rows["pickup_datetime"] = pd.to_datetime(["2024-01-10 23:59", "2024-01-11 00:01"])
    x = fb.transform(rows)
    gap = np.hypot(x["hour_sin"].diff().iloc[1], x["hour_cos"].diff().iloc[1])
    assert gap < 0.01  # 23:59 and 00:01 are neighbours, not 24 hours apart


def test_target_encoding_shrinks_rare_pairs(zones):
    df = pd.DataFrame(
        {
            "pickup_datetime": pd.to_datetime(["2024-01-02 10:00"] * 4),
            "pu_location_id": ["1", "1", "1", "2"],
            "do_location_id": ["5", "5", "5", "9"],
            "vendor_id": ["1"] * 4,
            "passenger_count": [1.0] * 4,
            "trip_distance": [1.0] * 4,
            "duration_min": [10.0, 10.0, 10.0, 60.0],
        }
    )
    fb = FeatureBuilder(zones, smoothing=50).fit(df)
    rare = fb.pair_stats_["2_9"]
    assert abs(rare - fb.global_mean_) < abs(np.log1p(60) - fb.global_mean_) * 0.1


def test_unseen_pair_gets_global_mean(clean_frame, zones):
    fb = FeatureBuilder(zones).fit(clean_frame)
    row = clean_frame.head(1).assign(pu_location_id="999", do_location_id="998")
    assert fb.transform(row)["zone_pair_te"].iloc[0] == pytest.approx(fb.global_mean_, rel=1e-5)


def test_single_row_equals_batch_row(clean_frame, zones):
    """Training/serving skew guard: the API transforms one row at a time."""
    fb = FeatureBuilder(zones).fit(clean_frame)
    batch = fb.transform(clean_frame.head(50))
    one = fb.transform(clean_frame.iloc[[17]])
    pd.testing.assert_frame_equal(batch.iloc[[17]].drop(columns="is_holiday"), one.drop(columns="is_holiday"))


def test_save_load_roundtrip(tmp_path, clean_frame, zones):
    fb = FeatureBuilder(zones).fit(clean_frame)
    fb.save(tmp_path / "features.json")
    fb2 = FeatureBuilder.load(tmp_path / "features.json")
    pd.testing.assert_frame_equal(fb.transform(clean_frame.head(100)), fb2.transform(clean_frame.head(100)))


def test_transform_before_fit_raises(zones, clean_frame):
    with pytest.raises(RuntimeError):
        FeatureBuilder(zones).transform(clean_frame.head(1))
