"""Provider-agnostic chat model factory + robust structured output.

Default: an open instruction-tuned model on Hugging Face Inference Providers
(pay-per-use API, no GPU to manage). Swap by environment variable only:

  TAXIETA_LLM_PROVIDER=huggingface  TAXIETA_LLM_MODEL=Qwen/Qwen2.5-7B-Instruct   (HF_TOKEN required)
  TAXIETA_LLM_PROVIDER=vllm         TAXIETA_LLM_BASE_URL=http://vllm.llm.svc:8000/v1   (self-hosted on AKS)
  TAXIETA_LLM_PROVIDER=ollama       TAXIETA_LLM_BASE_URL=http://localhost:11434/v1     (laptop)
  TAXIETA_LLM_PROVIDER=fake         (tests, CI, offline demos)
"""

from __future__ import annotations

import json
import logging
import re
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from taxieta.config import Settings, get_settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def get_chat_model(settings: Settings | None = None, fake_responses: list[str] | None = None) -> BaseChatModel:
    s = settings or get_settings()
    if s.llm_provider == "fake" or fake_responses is not None:
        return FakeListChatModel(responses=fake_responses or ['{"note": "fake model"}'])
    if s.llm_provider == "huggingface":
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

        endpoint = HuggingFaceEndpoint(
            model=s.llm_model,
            provider="auto",
            task="text-generation",
            max_new_tokens=s.llm_max_tokens,
            temperature=0.1,
            timeout=120,
        )
        return ChatHuggingFace(llm=endpoint)
    if s.llm_provider in {"vllm", "ollama"}:
        # Both expose an OpenAI-compatible API.
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=s.llm_model,
            base_url=s.llm_base_url,
            api_key="not-needed",
            temperature=0.1,
            max_tokens=s.llm_max_tokens,
            timeout=120,
        )
    raise ValueError(f"unknown LLM provider {s.llm_provider!r}")


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict:
    """Open models often wrap JSON in prose or ```json fences: take the outermost object."""
    match = _JSON_BLOCK.search(text)
    if not match:
        raise ValueError("no JSON object in model output")
    return json.loads(match.group(0))


def structured_call(llm: BaseChatModel, system: str, user: str, schema: type[T], retries: int = 1) -> T:
    """Ask for JSON matching `schema`, validate with Pydantic, feed errors back once.

    Works with any chat model (no reliance on provider-specific function calling),
    which matters for open models where tool-call support varies.
    """
    schema_hint = json.dumps(schema.model_json_schema(), indent=1)
    messages: list[BaseMessage] = [
        SystemMessage(f"{system}\n\nRespond with ONE JSON object only, matching this JSON schema:\n{schema_hint}"),
        HumanMessage(user),
    ]
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        raw = llm.invoke(messages).content
        text = raw if isinstance(raw, str) else json.dumps(raw)
        try:
            return schema.model_validate(extract_json(text))
        except (ValueError, ValidationError) as err:
            last_err = err
            log.warning("structured output invalid (attempt %d): %s", attempt + 1, err)
            messages += [HumanMessage(f"That was not valid. Error: {err}. Return only the corrected JSON object.")]
    raise RuntimeError(f"LLM failed to produce valid {schema.__name__}") from last_err
