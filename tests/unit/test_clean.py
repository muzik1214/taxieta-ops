import numpy as np
import pandas as pd
import pytest

from taxieta.data.clean import clean_trips, downcast
from taxieta.data.schemas import CLEAN_SCHEMA, RAW_SCHEMA, schema_diff
from taxieta.data.synthetic import make_trips


def test_raw_synthetic_matches_contract(raw_trips):
    RAW_SCHEMA.validate(raw_trips)


def test_clean_output_satisfies_clean_contract(clean_frame):
    CLEAN_SCHEMA.validate(clean_frame)


def test_report_counts_add_up(raw_trips):
    clean, report = clean_trips(raw_trips, "2024-01")
    assert report.rows_in == len(raw_trips)
    assert report.rows_out == len(clean)
    assert sum(report.dropped.values()) == report.rows_in - report.rows_out
    assert 0 < report.drop_rate < 0.15


@pytest.mark.parametrize(
    "column,value,rule",
    [
        ("fare_amount", -5.0, "negative_fare"),
        ("PULocationID", 264, "unknown_zone"),
        ("trip_distance", 0.0, "distance_out_of_range"),
    ],
)
def test_each_rule_catches_its_defect(column, value, rule):
    df = make_trips(200, "2024-01", seed=3, dirty_frac=0.0)
    df.loc[0, column] = value
    _, report = clean_trips(df, "2024-01")
    assert report.dropped[rule] >= 1


def test_out_of_month_pickups_are_dropped():
    df = make_trips(200, "2024-01", seed=4, dirty_frac=0.0)
    df.loc[:9, "tpep_pickup_datetime"] = pd.Timestamp("2023-06-01 10:00")
    df.loc[:9, "tpep_dropoff_datetime"] = pd.Timestamp("2023-06-01 10:20")
    _, report = clean_trips(df, "2024-01")
    assert report.dropped["pickup_outside_month"] == 10


def test_missing_passenger_count_imputed_not_dropped():
    df = make_trips(100, "2024-01", seed=5, dirty_frac=0.0)
    df["passenger_count"] = np.nan
    clean, _ = clean_trips(df, "2024-01")
    assert (clean["passenger_count"] == 1).all()


def test_downcast_halves_float_memory(raw_trips):
    before = raw_trips.select_dtypes("float64").memory_usage(deep=True).sum()
    after = downcast(raw_trips).select_dtypes("float32").memory_usage(deep=True).sum()
    assert after <= before / 2 + 1024


def test_schema_diff_flags_2025_congestion_column():
    cols = list(make_trips(50, "2025-01").columns)
    assert schema_diff(cols)["optional_present"] == ["cbd_congestion_fee"]
    assert schema_diff([c for c in cols if c != "trip_distance"])["missing"] == ["trip_distance"]
