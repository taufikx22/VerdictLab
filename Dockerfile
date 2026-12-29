FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VERDICTLAB_DB_PATH=/app/artifacts/verdictlab.db \
    VERDICTLAB_CACHE_DIR=/app/artifacts/cache \
    VERDICTLAB_ARTIFACTS_DIR=/app/artifacts

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY experiments ./experiments
COPY dashboards ./dashboards
COPY data ./data

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    useradd --create-home --shell /usr/sbin/nologin verdictlab && \
    mkdir -p /app/artifacts/cache && \
    chown -R verdictlab:verdictlab /app/artifacts /app/data

USER verdictlab

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "verdictlab.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
