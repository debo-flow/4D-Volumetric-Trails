FROM mcr.microsoft.com/devcontainers/python:3.13-bookworm

# Headless EGL + Mesa Vulkan Lavapipe for GPU-less Codespaces & CI rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates libegl1 libgl1 libgomp1 mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*

# Pinned official Astral uv binary (zero third-party feature risk)
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /usr/local/bin/

# Prevent Codespaces restart symlink breakage & enforce PEP 686 UTF-8
ENV UV_LINK_MODE=copy \
    UV_PYTHON_PREFERENCE=only-system \
    UV_COMPILE_BYTECODE=1 \
    UV_CACHE_DIR=/home/vscode/.cache/uv \
    PYTHONUTF8=1 \
    EGL_PLATFORM=surfaceless \
    VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json

RUN mkdir -p /home/vscode/.cache/uv && chown -R vscode:vscode /home/vscode/.cache
USER vscode
