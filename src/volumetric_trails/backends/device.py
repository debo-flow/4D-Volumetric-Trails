from __future__ import annotations

import hashlib
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

BackendKind = Literal["onnx", "torch", "numpy"]
ALLOWED_CHECKPOINT_SUFFIXES = {".onnx", ".safetensors"}


@dataclass(frozen=True)
class ComputeProfile:
    backend: BackendKind
    device: str
    ort_providers: tuple[str, ...]
    allow_fp16: bool
    supports_fp64: bool


def resolve_compute_profile(prefer_torch: bool = False) -> ComputeProfile:
    """Select the optimal cross-OS compute backend without crashing on unsupported GPUs."""
    if platform.system() == "Darwin" and platform.machine().lower() == "arm64":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.75")

    if prefer_torch:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                return ComputeProfile(
                    "torch",
                    "cuda",
                    ("CUDAExecutionProvider", "CPUExecutionProvider"),
                    True,
                    True,
                )
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                return ComputeProfile(
                    "torch",
                    "xpu",
                    ("OpenVINOExecutionProvider", "CPUExecutionProvider"),
                    True,
                    True,
                )
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return ComputeProfile(
                    "torch",
                    "mps",
                    ("CoreMLExecutionProvider", "CPUExecutionProvider"),
                    True,
                    False,
                )
        except ImportError:
            pass

    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        avail = set(ort.get_available_providers())
        ordered = tuple(
            p
            for p in (
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "CoreMLExecutionProvider",
                "ROCMExecutionProvider",
                "OpenVINOExecutionProvider",
                "CPUExecutionProvider",
            )
            if p in avail
        ) or ("CPUExecutionProvider",)
        mapping = {
            "CUDAExecutionProvider": ("cuda", True, True),
            "DmlExecutionProvider": ("dml", True, False),
            "CoreMLExecutionProvider": ("coreml", True, False),
            "ROCMExecutionProvider": ("rocm", True, True),
            "OpenVINOExecutionProvider": ("xpu", True, True),
            "CPUExecutionProvider": ("cpu", False, True),
        }
        dev, fp16, fp64 = mapping.get(ordered[0], ("cpu", False, True))
        return ComputeProfile("onnx", dev, ordered, fp16, fp64)
    except ImportError:
        return ComputeProfile("numpy", "cpu", (), False, True)


def verify_model_integrity(path: Path, expected_sha256: str | None = None) -> Path:
    """Block pickle RCE formats (.pt/.pth/.bin) and verify SHA-256 on safe formats."""
    suffix = path.suffix.lower()
    if suffix not in ALLOWED_CHECKPOINT_SUFFIXES:
        raise ValueError(
            f"Unsafe checkpoint format {suffix!r} rejected (CWE-502). "
            f"Use only {sorted(ALLOWED_CHECKPOINT_SUFFIXES)}."
        )
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    if expected_sha256 is not None:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest().lower() != expected_sha256.strip().lower():
            raise RuntimeError(f"SHA-256 integrity mismatch for {path.name}")
    return path
