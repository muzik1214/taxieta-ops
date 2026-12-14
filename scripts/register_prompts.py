"""Push src/taxieta/agents/prompts/*.md to the MLflow prompt registry and point @production at them.

Prompts get versions, diffs and aliases like models do. Run from CD after a merge to main.
"""

import mlflow

from taxieta.agents.prompts import PROMPT_DIR
from taxieta.config import get_settings

mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
for path in sorted(PROMPT_DIR.glob("*.md")):
    name = f"taxieta-{path.stem}"
    p = mlflow.genai.register_prompt(
        name=name, template=path.read_text(encoding="utf-8"), commit_message="sync from repo"
    )
    mlflow.genai.set_prompt_alias(name, alias="production", version=p.version)
    print(f"{name} -> v{p.version} @production")
