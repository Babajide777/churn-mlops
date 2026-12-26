# syntax=docker/dockerfile:1.7
# Two images from one file:
#   runtime  the API without a model; Compose mounts models/ into it
#   release  the API with the trained model inside, ready to deploy (the default)

ARG PYTHON_VERSION=3.13

# ---------------------------------------------------------------- builder
FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Only the lockfile reaches this stage, so code changes never invalidate the
# dependency layer. --no-default-groups leaves out the dev and training libraries.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-default-groups --no-install-project

# ---------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app \
    ENVIRONMENT=production \
    LOG_JSON=true

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app

WORKDIR /app

COPY --from=builder /app/.venv ./.venv
COPY churn ./churn
COPY app ./app

USER app

EXPOSE 8000

# Liveness only. Load balancers should use /ready, which also checks the model.
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status != 200)"]

# Uvicorn reads WEB_CONCURRENCY (worker processes, default 1) and FORWARDED_ALLOW_IPS
# (which proxies may set X-Forwarded-*; set it to your load balancer's address).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]

# ---------------------------------------------------------------- release
# Code and model ship together, so rolling back the image rolls back both.
# If this step can't find the files, train and promote a model first.
FROM runtime AS release

COPY models/model.onnx models/metadata.json ./models/
