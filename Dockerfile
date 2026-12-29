FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.8.17 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dependencies change rarely, so they get their own layer. On Linux this is the CPU build of torch.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY README.md ./
COPY src ./src
COPY corpus ./corpus
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev \
    && useradd --system --uid 10001 app \
    && mkdir -p data /models && chown app data /models

USER app
# Models are downloaded on first use into a volume; they are too large for the image.
ENV PATH=/app/.venv/bin:$PATH HF_HOME=/models HF_HUB_DISABLE_TELEMETRY=1
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=300s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4)"]
CMD ["uvicorn", "--factory", "nautilus.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
