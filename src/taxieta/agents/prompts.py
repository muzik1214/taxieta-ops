"""Prompt management: versioned in the MLflow prompt registry, with the repo copy as fallback.

`scripts/register_prompts.py` pushes prompts/*.md to MLflow. At runtime agents load
`prompts:/<name>@production`; if the registry is unreachable they use the file in
the repo, so an MLflow outage never stops the agents.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).with_name("prompts")
log = logging.getLogger(__name__)


@lru_cache
def load_prompt(name: str, alias: str = "production") -> str:
    try:
        import mlflow

        from taxieta.config import get_settings

        mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
        return mlflow.genai.load_prompt(f"prompts:/taxieta-{name}@{alias}").template
    except Exception:  # noqa: BLE001 - registry optional
        log.debug("prompt %s not in registry, using repo copy", name)
        return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")
