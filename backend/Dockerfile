FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 inspectai \
    && install -d -o inspectai -g inspectai /state/uploads /state/qdrant

ARG TORCH_BUILD=cpu
COPY requirements-dev.lock requirements-ml.lock requirements-rag.lock ./
RUN case "$TORCH_BUILD" in cpu|cu126) ;; *) exit 1 ;; esac \
    && pip install --no-deps --index-url "https://download.pytorch.org/whl/$TORCH_BUILD" \
       "torch==2.10.0+$TORCH_BUILD" "torchvision==0.25.0+$TORCH_BUILD"
COPY pyproject.toml README.md ./
COPY backend/src backend/src
COPY ml/src ml/src
COPY rag/src rag/src
RUN pip install -c requirements-dev.lock -c requirements-ml.lock -c requirements-rag.lock \
    ".[ml,rag]" opencv-python-headless && pip check
COPY backend/alembic.ini backend/
COPY backend/migrations backend/migrations
USER inspectai
ENV HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
CMD ["sh", "-ec", "alembic -c backend/alembic.ini upgrade head && exec uvicorn inspectai_backend.main:create_app --factory --host 0.0.0.0 --port 8000 --workers 1"]
