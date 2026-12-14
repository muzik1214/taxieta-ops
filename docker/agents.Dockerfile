# Agent service: LangGraph graphs + ops copilot API.
# syntax=docker/dockerfile:1.7
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip wheel --wheel-dir /wheels ".[agents,serve]"

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_TELEMETRY=true
RUN useradd --create-home --uid 10001 app
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels
COPY configs /app/configs
COPY docs /app/docs
ENV TAXIETA_PARAMS_PATH=/app/configs/params.yaml
USER 10001
WORKDIR /app
EXPOSE 8090
CMD ["uvicorn", "taxieta.agents.service:app", "--host", "0.0.0.0", "--port", "8090"]
