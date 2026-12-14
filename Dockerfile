# API image: FastAPI + LangGraph agent + ingestion. CPU-only torch keeps it small enough for a t3 instance.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/opt/hf \
    PATH=/app/.venv/bin:$PATH

RUN pip install --no-cache-dir uv==0.13.15
WORKDIR /app

# Dependencies first (cached layer), without dev/eval groups.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

# Bake the embedding model into the image so containers start offline.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY app ./app
COPY config ./config
COPY data ./data
COPY docs ./docs

# Files stay root-owned and read-only for the app user (a chown would duplicate the 1.7 GB venv layer).
RUN useradd --create-home --uid 10001 mineguard
USER mineguard
ENV HF_HUB_OFFLINE=1

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

# Ingestion is idempotent: the first start loads data (~1-2 min), later starts skip it.
CMD ["sh", "-c", "python -m app.ingest && exec uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --workers 2"]
