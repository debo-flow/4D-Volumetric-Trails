# 4D Volumetric Trails (v5.1 — Cross-OS Neural ONNX & Codespaces Edition)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/debo-flow/4D-Volumetric-Trails)
[![Cross-OS CI](https://github.com/debo-flow/4D-Volumetric-Trails/actions/workflows/ci.yml/badge.svg)](https://github.com/debo-flow/4D-Volumetric-Trails/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-MIT-blue)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)

A production-grade, cross-OS 4D volumetric motion trail reconstruction pipeline and offline
3-Tab **WebGPU-ready / WebGL2 / 2D-Canvas Studio** supporting **Windows (`x86_64` & `ARM64`),
macOS (Apple Silicon & Intel), Linux (`x86_64` & `ARM64`), Multi-Arch Docker, and GitHub Codespaces**.

## 1. One-Click Launch in GitHub Codespaces
1. Extract this `.zip` and push the contents to your GitHub repository.
2. Click **Code -> Codespaces -> Create codespace on main**.
3. `.devcontainer/post-create.sh` automatically provisions Python 3.13 + `uv`, headless EGL and
   Mesa Vulkan Lavapipe drivers, syncs dependencies, runs `volumetric-trails doctor`, and builds
   an instant 4D demo scene in `demo_output/`.
4. Launch the interactive 3-Tab Studio (port `8000` auto-forwards and opens in your browser with
   automatic GitHub Codespaces `Host` allowlisting):
   ```bash
   uv run volumetric-trails serve --data-dir demo_output
   ```

## 2. Local Cross-OS Quickstart (Windows / macOS / Linux)
```bash
# Universal core install (Windows x64/ARM64, macOS Apple Silicon/Intel, Linux x64/ARM64)
uv sync --extra ort

# Optional hardware acceleration extras:
# Windows DirectX 12 GPU (NVIDIA/AMD/Intel/Qualcomm): uv sync --extra directml
# NVIDIA CUDA 13.x (Linux & Windows x64):             uv sync --extra ort --extra torch-cu130
# AMD ROCm (Linux):                                   uv sync --extra ort --extra torch-rocm
# Intel XPU (Linux & Windows):                        uv sync --extra ort --extra torch-xpu

# Optional: Download SHA-256-verified Apache-2.0 Depth + MIT BiRefNet ONNX weights
uv run volumetric-trails download-models

uv run volumetric-trails doctor
uv run volumetric-trails demo --output demo_output --serve
```

## 3. Process Your Own Video (CLI or Web Studio)
- **Web Studio:** Open the **Pipeline Studio** tab to upload any `.mp4`/`.mov`/`.webm` video or
  run an instant synthetic demo, inspect the result in the **Interactive 4D Viewer**, and play or
  download the H.264 showcase in the **MP4 Exporter** tab.
- **CLI:**
  ```bash
  uv run volumetric-trails process input.mp4 --output my_4d_scene
  uv run volumetric-trails serve --data-dir my_4d_scene
  ```

## 4. Multi-Arch Docker & GPU Compose
```bash
docker compose run --rm viewer-cpu demo --output /data/output
docker compose up --build                    # Universal CPU (linux/amd64 & linux/arm64)
docker compose --profile cuda up --build     # NVIDIA GPU
docker compose --profile rocm up --build     # AMD ROCm GPU
```

## 5. Security & Portability Highlights
- **Zero `shell=True` command injection (CWE-78)** and **zero pickle `.pt` RCE (CWE-502)** — only
  SHA-256-verified `.onnx` / `.safetensors` weights are accepted.
- **Cross-OS Path Confinement (CWE-22):** Blocks POSIX `../`, Windows `..\`, drive letters, NUL
  bytes, and symlink escapes.
- **Anti-DNS-Rebinding + Codespaces Support:** Binds `127.0.0.1` by default with
  `TrustedHostMiddleware` dynamically allowlisting your exact Codespace forwarded URL.
- **Safari/iOS Video Scrubbing:** RFC 9110 `HTTP 206 Partial Content` streaming with bounded async
  chunk reads and H.264 `yuv420p` + `+faststart` encoding.
