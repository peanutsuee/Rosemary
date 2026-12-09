FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ROSEMARY_DB_PATH=/data/rosemary.db \
    ROSEMARY_BACKUP_ENDPOINT_ENABLED=false

WORKDIR /app

COPY pyproject.toml README.md PROMPT.md ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && mkdir -p /data

VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()" || exit 1

ENTRYPOINT ["rosemary"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
