from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from volumetric_trails.backends.device import verify_model_integrity
from volumetric_trails.core.config import PipelineConfig
from volumetric_trails.core.paths import get_app_dirs

ModelTask = Literal["depth", "segmentation"]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    task: ModelTask
    license: str
    url: str
    filename: str
    sha256: str
    approx_mb: float
    description: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "depth-small-q8": ModelSpec(
        key="depth-small-q8",
        task="depth",
        license="Apache-2.0",
        url=(
            "https://huggingface.co/onnx-community/depth-anything-v2-small/"
            "resolve/main/onnx/model_quantized.onnx"
        ),
        filename="depth_anything_v2_small_q8.onnx",
        sha256="fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d",
        approx_mb=27.3,
        description="Depth Anything V2 Small (INT8 ONNX, fast cross-OS default)",
    ),
    "depth-small-fp32": ModelSpec(
        key="depth-small-fp32",
        task="depth",
        license="Apache-2.0",
        url=(
            "https://huggingface.co/onnx-community/depth-anything-v2-small/"
            "resolve/main/onnx/model.onnx"
        ),
        filename="depth_anything_v2_small_fp32.onnx",
        sha256="afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
        approx_mb=99.1,
        description="Depth Anything V2 Small (FP32 ONNX, highest depth precision)",
    ),
    "birefnet-lite": ModelSpec(
        key="birefnet-lite",
        task="segmentation",
        license="MIT",
        url=(
            "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/"
            "resolve/de15b22ba131738a16dff04aab8bdf8dc32e3ac1/onnx/model.onnx"
        ),
        filename="birefnet_lite_fp32.onnx",
        sha256="5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
        approx_mb=213.6,
        description="BiRefNet-Lite Swin-T (FP32 ONNX, pinned commit, commercial-safe)",
    ),
}

DEFAULT_MODEL_KEYS: tuple[str, ...] = ("depth-small-q8", "birefnet-lite")


def get_models_dir(models_dir: Path | None = None) -> Path:
    """Return OS-standard cache directory for verified ONNX model weights."""
    target = models_dir if models_dir is not None else (get_app_dirs()["cache"] / "models")
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_model_path(spec: ModelSpec, models_dir: Path | None = None) -> Path:
    """Return destination path for a given ModelSpec."""
    return get_models_dir(models_dir) / spec.filename


def is_model_cached(spec: ModelSpec, models_dir: Path | None = None, verify: bool = False) -> bool:
    """Check whether a model file exists in cache (and optionally passes SHA-256 verification)."""
    path = get_model_path(spec, models_dir)
    if not path.is_file():
        return False
    if not verify:
        return True
    try:
        verify_model_integrity(path, spec.sha256)
    except (OSError, RuntimeError, ValueError):
        return False
    return True


def download_model(
    key: str,
    models_dir: Path | None = None,
    force: bool = False,
    timeout_sec: float = 60.0,
    progress_cb: Callable[[int, int], None] | None = None,
) -> Path:
    """Download an ONNX model over HTTPS, verify its SHA-256 digest, and atomically cache it."""
    if key not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Unknown model key {key!r}. Available: {valid}")

    spec = MODEL_REGISTRY[key]
    parsed = urllib.parse.urlparse(spec.url)
    if parsed.scheme != "https":
        raise ValueError(f"Refusing non-HTTPS model URL: {spec.url!r}")

    cache_dir = get_models_dir(models_dir)
    dest = cache_dir / spec.filename

    if not force and dest.is_file():
        try:
            verify_model_integrity(dest, spec.sha256)
            size = dest.stat().st_size
            if progress_cb is not None:
                progress_cb(size, size)
            return dest
        except RuntimeError:
            dest.unlink(missing_ok=True)

    req = urllib.request.Request(  # noqa: S310
        spec.url,
        headers={"User-Agent": "volumetric-trails/5.1.0 (+https://github.com/debo-flow)"},
    )
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=str(cache_dir))
    tmp_path = Path(tmp_name)
    fd_owned = True
    digest = hashlib.sha256()
    downloaded = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:  # noqa: S310
            total_hdr = resp.headers.get("Content-Length")
            total_bytes = int(total_hdr) if total_hdr and total_hdr.isdigit() else 0
            fd_owned = False
            with os.fdopen(fd, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    digest.update(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(downloaded, total_bytes)
                fh.flush()
                os.fsync(fh.fileno())
    except Exception:
        if fd_owned:
            os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise

    actual_sha = digest.hexdigest().lower()
    if actual_sha != spec.sha256.lower():
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 verification failed for {spec.key}: "
            f"expected {spec.sha256[:12]}..., got {actual_sha[:12]}..."
        )

    tmp_path.replace(dest)
    return dest


def resolve_cached_models(
    models_dir: Path | None = None,
    verify: bool = False,
) -> dict[ModelTask, tuple[ModelSpec, Path]]:
    """Locate cached depth and segmentation ONNX models in preference order."""
    cache_dir = get_models_dir(models_dir)
    found: dict[ModelTask, tuple[ModelSpec, Path]] = {}
    preference: tuple[str, ...] = ("depth-small-q8", "depth-small-fp32", "birefnet-lite")

    for key in preference:
        spec = MODEL_REGISTRY[key]
        if spec.task in found:
            continue
        candidate = cache_dir / spec.filename
        if not candidate.is_file():
            continue
        if verify:
            try:
                verify_model_integrity(candidate, spec.sha256)
            except (OSError, RuntimeError, ValueError):
                continue
        found[spec.task] = (spec, candidate)
    return found


def auto_wire_cached_models(
    config: PipelineConfig,
    models_dir: Path | None = None,
) -> PipelineConfig:
    """Populate unset ONNX depth/segmentation paths from verified local cache when enabled."""
    if not config.auto_use_cached_models:
        return config
    cached = resolve_cached_models(models_dir=models_dir, verify=False)
    depth_path = config.depth_model_path
    depth_sha = config.depth_model_sha256
    seg_path = config.seg_model_path
    seg_sha = config.seg_model_sha256

    if depth_path is None and "depth" in cached:
        spec, path = cached["depth"]
        depth_path = path
        depth_sha = spec.sha256

    if seg_path is None and "segmentation" in cached:
        spec, path = cached["segmentation"]
        seg_path = path
        seg_sha = spec.sha256

    return replace(
        config,
        depth_model_path=depth_path,
        depth_model_sha256=depth_sha,
        seg_model_path=seg_path,
        seg_model_sha256=seg_sha,
    )
