FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TOOLGATE_PORT=8080

RUN groupadd --system toolgate \
    && useradd --system --gid toolgate --create-home --home-dir /home/toolgate toolgate \
    && mkdir -p /app /data \
    && chown -R toolgate:toolgate /app /data

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && chown -R toolgate:toolgate /app

USER toolgate

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD ["python", "-c", "import json, os, sys, urllib.request; port = os.environ.get('TOOLGATE_PORT', '8080'); resp = urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2); body = json.loads(resp.read().decode('utf-8')); sys.exit(0 if resp.status == 200 and body.get('status') == 'ok' else 1)"]

ENTRYPOINT ["toolgate"]
CMD ["serve", "--mock-upstream", "--host", "0.0.0.0", "--port", "8080", "--enforce-schema"]
