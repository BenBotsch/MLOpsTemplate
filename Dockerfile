# Serving image: the API with one exported bundle, without MLflow or the training data.
# Build after `mlops export`, so that bundle/ exists.
# A stage of its own, so that Dependabot sees new uv versions.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

# Patch version and digest: a new patch release reaches Dependabot as a version update.
FROM python:3.12.16-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY src ./src
RUN uv sync --frozen --no-default-groups
COPY bundle ./bundle

RUN useradd --system --uid 10001 app
USER app
EXPOSE 8000
HEALTHCHECK CMD ["/app/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
CMD ["/app/.venv/bin/mlops", "serve", "--host", "0.0.0.0", "--port", "8000"]
