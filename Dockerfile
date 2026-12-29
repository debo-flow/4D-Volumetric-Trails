# syntax=docker/dockerfile:1.9
FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

ARG UV_EXTRA="ort"
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1

WORKDIR /app

# Note: After generating and committing uv.lock, add `--locked` to `uv sync` for strict CI builds.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-editable --extra "${UV_EXTRA}"

FROM python:3.13-slim AS runner

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates libegl1 libgl1 libgomp1 mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser

COPY --from=builder --chown=10001:10001 /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUTF8=1 \
    EGL_PLATFORM=surfaceless \
    VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json \
    XDG_CACHE_HOME=/data/cache \
    XDG_DATA_HOME=/data/output

WORKDIR /data
RUN mkdir -p /data/cache /data/output && chown -R 10001:10001 /data
USER 10001

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

ENTRYPOINT ["volumetric-trails"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000", "--data-dir", "/data/output"]
