#!/usr/bin/env bash
set -euo pipefail

echo "[Codespaces] Syncing Python 3.13 environment via uv..."
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[Codespaces] NVIDIA GPU detected — installing ONNX Runtime + CUDA PyTorch extras."
  uv sync --extra ort --extra torch-cu130 --group dev
else
  echo "[Codespaces] Installing universal ONNX Runtime core + dev tools."
  uv sync --extra ort --group dev
fi

echo "[Codespaces] Running cross-OS environment diagnostics..."
uv run volumetric-trails doctor

echo "[Codespaces] Generating instant 4D demo scene in ./demo_output ..."
uv run volumetric-trails demo --output demo_output --frames 48

echo ""
echo "==================================================================="
echo " 4D Volumetric Trails Studio is ready in GitHub Codespaces!"
echo " Launch the interactive 3-Tab Studio on forwarded port 8000:"
echo "   uv run volumetric-trails serve --data-dir demo_output"
echo "==================================================================="
