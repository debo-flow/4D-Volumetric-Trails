# Third-Party Notices & Model Weight Licensing

## Core Python Stack (Commercial-Friendly Defaults)
- **NumPy & SciPy**: BSD-3-Clause
- **OpenCV (`opencv-python-headless`)**: Apache-2.0 / MIT wrapper
- **PyAV (`av`)**: BSD-3-Clause bindings (inspect bundled FFmpeg build flags via `ffmpeg -version`
  before proprietary redistribution, or link an LGPL FFmpeg on Linux/macOS with `--no-binary av`)
- **Trimesh & fast-simplification**: MIT
- **ONNX Runtime & ONNX Runtime DirectML**: MIT
- **FastAPI, Uvicorn, Typer, Rich, Pydantic Settings, platformdirs**: MIT / BSD

## Commercial-Safe Default Pretrained Weights
- **Depth Anything V2 Small (24.8M, ViT-S / Q8 ONNX)**: Apache-2.0
  *(Base and Large variants carry CC-BY-NC-4.0 and are excluded from defaults.)*
- **Depth Anything 3 Small / Base / Mono-Large / Metric-Large**: Apache-2.0
  *(Verify upstream model-card notes prior to commercial release; Giant variants are CC-BY-NC-4.0.)*
- **BiRefNet / BiRefNet-Lite ONNX**: MIT License
- **U2-Net**: Apache-2.0
