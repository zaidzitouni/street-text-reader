# The Debian release is fixed: it decides the Tesseract version (bookworm: 5.3).
FROM python:3.14-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-fra tesseract-ocr-ara \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

# Dependencies first: this layer is reused while uv.lock does not change.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src/ ./src/
RUN uv sync --locked --no-dev --no-editable

# The container runs with the id of the host user (see compose.yml), who has no
# home folder here. Matplotlib needs a place for its cache.
ENV PATH="/app/.venv/bin:$PATH" \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONUNBUFFERED=1

USER 1000:1000

ENTRYPOINT ["street-text-reader"]
CMD ["--help"]
