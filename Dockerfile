# syntax=docker/dockerfile:1
FROM python:3.14-slim-trixie AS base
# .pyc files off (read-only fs), unbuffered output, no interpreter downloads, copy link mode
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy


FROM base AS build
ARG ENABLE_LLMLINGUA=0
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    NLTK_DATA=/opt/venv/share/nltk_data \
    TIKTOKEN_CACHE_DIR=/opt/venv/share/tiktoken \
    HF_HOME=/opt/venv/share/huggingface
WORKDIR /build
COPY pyproject.toml uv.lock ./

RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$ENABLE_LLMLINGUA" = "1" ]; then \
        uv sync --frozen --no-dev --extra compressor --no-install-project --no-editable; \
    else \
        uv sync --frozen --no-dev --no-install-project --no-editable; \
    fi

# Pre-download NLTK, tiktoken BPE, and LLMLingua-2 weights only when ENABLE_LLMLINGUA=1
RUN mkdir -p "$NLTK_DATA" "$TIKTOKEN_CACHE_DIR" "$HF_HOME" \
 && /opt/venv/bin/python -c "\
import nltk; \
nltk.download('punkt', download_dir='$NLTK_DATA'); \
nltk.download('punkt_tab', download_dir='$NLTK_DATA')" \
 && if [ "$ENABLE_LLMLINGUA" = "1" ]; then \
        /opt/venv/bin/python -c "\
import tiktoken; \
from llmlingua import PromptCompressor; \
tiktoken.encoding_for_model('gpt-3.5-turbo'); \
PromptCompressor(model_name='microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank', use_llmlingua2=True, device_map='cpu')"; \
    fi \
 && chmod -R a+rX /opt/venv

COPY src ./src
# Required by the toml file
COPY README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$ENABLE_LLMLINGUA" = "1" ]; then \
        uv sync --frozen --no-dev --extra compressor --no-editable; \
    else \
        uv sync --frozen --no-dev --no-editable; \
    fi


FROM base AS app
# Non-login user with a fixed id (1000 is often taken in Ubuntu-style images)
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin harness \
 && mkdir -p /data \
 && chown harness:harness /data

ENV NLTK_DATA=/opt/venv/share/nltk_data \
    TIKTOKEN_CACHE_DIR=/opt/venv/share/tiktoken \
    HF_HOME=/opt/venv/share/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TQDM_DISABLE=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1

COPY --from=build /opt/venv /opt/venv
USER harness
WORKDIR /data
ENTRYPOINT ["/opt/venv/bin/ipsolver"]
# Might need to be changed later
CMD ["harness", "/app/config.toml"]


FROM base AS sandbox
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        default-jdk-headless \
        maven \
        nodejs \
        npm \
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

# Pre-warm Maven local repository with JUnit Jupiter & Surefire plugins for offline sandbox execution
RUN mkdir -p /tmp/mvn-warmup /opt/m2 \
 && cp -r /opt/harness-src/src/ipsolver/l2_tools/implementations/project_templates/java/. /tmp/mvn-warmup/ \
 && mvn -B -f /tmp/mvn-warmup/pom.xml -Dmaven.repo.local=/opt/m2 test dependency:go-offline \
 && rm -rf /tmp/mvn-warmup \
 && chmod -R a+rX /opt/m2

# Warmups, cached unless the dependencies change
RUN mkdir -p /opt/pyright-cache \
 && echo 'x: int = 1' > /tmp/warmup.py \
 && /opt/venv/bin/pyright /tmp/warmup.py \
 && rm /tmp/warmup.py \
 && echo "pyright cache contents:" && ls -A /opt/pyright-cache \
 && chmod -R a+rX /opt/venv /opt/pyright-cache

ENV PATH="/opt/venv/bin:${PATH}" \
    UV_OFFLINE=1 \
    UV_CACHE_DIR=/tmp/uv-cache \
    RUFF_CACHE_DIR=/tmp/ruff-cache \
    MAVEN_ARGS="-o" \
    MAVEN_OPTS="-Xmx512m -XX:ActiveProcessorCount=2 -Dmaven.repo.local=/opt/m2"
USER sandbox
WORKDIR /workspace
EXPOSE 8080
ENTRYPOINT ["/opt/venv/bin/ipsolver"]
CMD ["sandbox"]
