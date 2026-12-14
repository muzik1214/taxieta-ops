import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from taxieta import config  # noqa: E402
from taxieta.data.clean import clean_trips  # noqa: E402
from taxieta.data.synthetic import make_trips, zone_table  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Every test gets its own MLflow DB, data dir and reports dir."""
    monkeypatch.setenv("TAXIETA_MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("TAXIETA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TAXIETA_REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("TAXIETA_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("TAXIETA_PREDICTION_LOG_DIR", str(tmp_path / "pred_logs"))
    monkeypatch.setenv("TAXIETA_LLM_PROVIDER", "fake")
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


@pytest.fixture(scope="session")
def zones() -> pd.DataFrame:
    return zone_table()


@pytest.fixture(scope="session")
def raw_trips() -> pd.DataFrame:
    return make_trips(20_000, "2024-01", seed=1)


@pytest.fixture(scope="session")
def clean_frame(raw_trips) -> pd.DataFrame:
    return clean_trips(raw_trips, "2024-01")[0]
