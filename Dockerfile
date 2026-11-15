FROM python:3.14-slim-trixie AS base
# .pyc files off (read-only fs), unbuffered output, no interpreter downloads, copy link mode
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy


FROM base AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-editable
COPY src ./src
# Required by the toml file
COPY README.md ./
RUN uv sync --frozen --no-dev --no-editable
# Download NLTK tokenizer data directly inside /opt/venv/share/nltk_data
RUN /opt/venv/bin/python -c "import nltk; nltk.download('punkt', download_dir='/opt/venv/share/nltk_data'); nltk.download('punkt_tab', download_dir='/opt/venv/share/nltk_data')"

FROM base AS app
# Non-login user with a fixed id (1000 is often taken in Ubuntu-style images)
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin harness && mkdir -p /data && chown harness:harness /data
COPY --from=build /opt/venv /opt/venv
ARG CONFIG_FILE=config/defaults.toml
COPY ${CONFIG_FILE} /app/config.toml
ENV IPSOLVER_CONFIG=/app/config.toml
USER harness
WORKDIR /data
ENTRYPOINT ["/opt/venv/bin/ipsolver"]
# Might need to be changed later
CMD ["harness", "/app/config.toml"]


FROM base AS sandbox
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10002 --no-create-home --shell /usr/sbin/nologin sandbox \
 && mkdir -p /workspace && chown sandbox:sandbox /workspace
ENV PYRIGHT_PYTHON_CACHE_DIR=/opt/pyright-cache

WORKDIR /opt/harness-src
COPY pyproject.toml uv.lock ./
RUN UV_PROJECT_ENVIRONMENT=/opt/venv uv sync --frozen --no-editable --no-install-project
COPY src ./src
COPY README.md ./
RUN UV_PROJECT_ENVIRONMENT=/opt/venv uv sync --frozen --no-editable

# Warmups, cached unless the dependencies change
RUN mkdir -p /opt/pyright-cache \
 && echo 'x: int = 1' > /tmp/warmup.py \
 && /opt/venv/bin/pyright /tmp/warmup.py \
 && rm /tmp/warmup.py \
 && echo "pyright cache contents:" && ls -A /opt/pyright-cache \
 && chmod -R a+rX /opt/venv /opt/pyright-cache
 RUN echo 'x: int = 1' > /tmp/warmup.py \
 && /opt/venv/bin/pyright /tmp/warmup.py && rm /tmp/warmup.py \
 && chmod -R a+rX /opt/venv /opt/pyright-cache

ENV PATH="/opt/venv/bin:${PATH}" \
    UV_OFFLINE=1 \
    UV_CACHE_DIR=/tmp/uv-cache \
    RUFF_CACHE_DIR=/tmp/ruff-cache
USER sandbox
WORKDIR /workspace
EXPOSE 8080
ENTRYPOINT ["/opt/venv/bin/ipsolver"]
CMD ["sandbox"]
