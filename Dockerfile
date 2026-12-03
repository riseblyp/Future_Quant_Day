# syntax=docker/dockerfile:1.7
#
# Future Quant Day — engine + dashboard in one image.
#
#   docker build -t future-quant-day .
#   docker run --rm --env-file .env -p 127.0.0.1:8765:8765 future-quant-day
#
# Secrets are never baked in: `.env` is excluded by .dockerignore and is supplied
# at run time (--env-file, compose, or Secret Manager on the VM).

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    DASHBOARD_HOST=0.0.0.0 \
    DASHBOARD_PORT=8765 \
    LOG_FORMAT=json

WORKDIR /app

# Dependencies first so the layer is cached across code changes.
COPY requirements.txt ./
RUN pip install -r requirements.txt \
 && python -m playwright install --with-deps chromium \
 && rm -rf /var/lib/apt/lists/*

# Unprivileged user; the engine only needs to write its own state directories.
RUN useradd --create-home --uid 10001 fqd \
 && mkdir -p /app/memory_store /app/logs \
 && chown -R fqd:fqd /app /ms-playwright

COPY --chown=fqd:fqd . .

USER fqd
EXPOSE 8765

# Liveness = the main loop wrote its heartbeat in the last 5 minutes.
HEALTHCHECK --interval=60s --timeout=10s --start-period=180s --retries=3 \
    CMD ["python", "check_alive.py"]

CMD ["python", "run.py"]
