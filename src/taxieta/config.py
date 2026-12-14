"""Typed access to configs/params.yaml and runtime settings.

Pipeline parameters live in YAML (reviewed in PRs). Runtime settings such as URIs
and credentials come from environment variables, never from the repo.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS = REPO_ROOT / "configs" / "params.yaml"


class Settings(BaseSettings):
    """Environment-driven settings. Prefix: TAXIETA_."""

    model_config = SettingsConfigDict(env_prefix="TAXIETA_", env_file=".env", extra="ignore")

    params_path: Path = DEFAULT_PARAMS
    data_dir: Path = REPO_ROOT / "data"
    artifacts_dir: Path = REPO_ROOT / "artifacts"
    # Local default: SQLite. In the platform: http://mlflow.mlops.svc.cluster.local:5000
    mlflow_tracking_uri: str = "sqlite:///" + str(REPO_ROOT / "mlflow.db")
    mlflow_experiment: str = "taxieta-duration"
    tf_serving_url: str = "http://localhost:8501/v1/models/taxieta:predict"
    prediction_log_dir: Path = REPO_ROOT / "data" / "prediction_logs"
    reports_dir: Path = REPO_ROOT / "reports"
    docs_dir: Path = REPO_ROOT / "docs"

    # Agent actions
    training_backend: str = "local"  # local | kfp
    kfp_host: str = "http://ml-pipeline-ui.kubeflow.svc.cluster.local"
    prometheus_url: str = "http://prometheus-operated.monitoring.svc:9090"
    github_repo: str = "muzik1214/taxieta-ops"
    agent_dry_run: bool = True  # PRs are only opened when explicitly set to false
    agent_max_llm_calls: int = 8

    # Agent / LLM settings (see taxieta.agents.llm)
    llm_provider: str = "huggingface"  # huggingface | vllm | ollama | fake
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    llm_base_url: str | None = None
    llm_max_tokens: int = 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def load_params(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else get_settings().params_path
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh)
