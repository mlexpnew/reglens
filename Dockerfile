# RegLens API: CPU-only image with models baked in, index built on first start.
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    REGLENS_CHROMA_DIR=/data/chroma \
    REGLENS_RAW_DIR=/data/raw \
    REGLENS_DB=/data/app/reglens.db \
    REGLENS_MANIFEST=/data/sources.csv \
    REGLENS_SEED_MANIFEST=/app/data/sources.csv

WORKDIR /app

# CPU wheel of torch first, so sentence-transformers does not pull CUDA (~3 GB saved)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[hf,agents,api]"

# Bake the embedding + reranker models so cold starts need no network
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"

COPY data/sources.csv /app/data/sources.csv
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh \
    && mkdir -p /data \
    && useradd --create-home --uid 10001 reglens \
    && mkdir -p /data && chown -R reglens /data /app

# starts as root only to fix the data disk's owner, then drops to `reglens`
# (see docker/entrypoint.sh)
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"

ENTRYPOINT ["/entrypoint.sh"]
CMD ["reglens-api"]
