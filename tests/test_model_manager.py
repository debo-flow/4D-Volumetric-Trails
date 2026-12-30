from __future__ import annotations

import hashlib
import io
from pathlib import Path
from unittest.mock import patch

import pytest

from volumetric_trails.backends.models import (
    MODEL_REGISTRY,
    ModelSpec,
    auto_wire_cached_models,
    download_model,
    is_model_cached,
    resolve_cached_models,
)
from volumetric_trails.core.config import PipelineConfig


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)
        self.headers = {"Content-Length": str(len(payload))}

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        self._buf.close()


def test_registry_specs_are_https_commercial_and_sha256_pinned() -> None:
    assert "depth-small-q8" in MODEL_REGISTRY
    assert "birefnet-lite" in MODEL_REGISTRY
    for spec in MODEL_REGISTRY.values():
        assert spec.url.startswith("https://")
        assert spec.license in {"Apache-2.0", "MIT"}
        assert len(spec.sha256) == 64
        int(spec.sha256, 16)


def test_download_verify_cache_hit_and_auto_wire(tmp_path: Path) -> None:
    payload = b"mock-onnx-model-bytes-v510"
    digest = hashlib.sha256(payload).hexdigest()
    custom_spec = ModelSpec(
        key="depth-small-q8",
        task="depth",
        license="Apache-2.0",
        url="https://example.invalid/model_quantized.onnx",
        filename="depth_anything_v2_small_q8.onnx",
        sha256=digest,
        approx_mb=0.1,
        description="Test depth model",
    )

    progress_calls: list[tuple[int, int]] = []
    with (
        patch.dict(MODEL_REGISTRY, {"depth-small-q8": custom_spec}),
        patch("urllib.request.urlopen", return_value=_FakeResponse(payload)) as mock_open,
    ):
        path = download_model(
            "depth-small-q8",
            models_dir=tmp_path,
            progress_cb=lambda d, t: progress_calls.append((d, t)),
        )
        assert path.is_file()
        assert path.read_bytes() == payload
        assert mock_open.call_count == 1
        assert progress_calls[-1] == (len(payload), len(payload))
        assert is_model_cached(custom_spec, tmp_path, verify=True)

        # Second call uses verified cache without re-fetching
        path2 = download_model("depth-small-q8", models_dir=tmp_path)
        assert path2 == path
        assert mock_open.call_count == 1

        # Auto-wiring injects cached model into PipelineConfig
        cached = resolve_cached_models(tmp_path, verify=True)
        assert "depth" in cached
        wired = auto_wire_cached_models(PipelineConfig(), models_dir=tmp_path)
        assert wired.depth_model_path == path
        assert wired.depth_model_sha256 == digest

        # Disabled auto-wiring leaves model paths unset
        disabled = auto_wire_cached_models(
            PipelineConfig(auto_use_cached_models=False), models_dir=tmp_path
        )
        assert disabled.depth_model_path is None


def test_download_rejects_tampered_sha256_and_non_https(tmp_path: Path) -> None:
    bad_url_spec = ModelSpec(
        key="insecure-test",
        task="depth",
        license="MIT",
        url="http://example.invalid/model.onnx",
        filename="bad.onnx",
        sha256="0" * 64,
        approx_mb=0.1,
        description="Insecure URL test",
    )
    with (
        patch.dict(MODEL_REGISTRY, {"insecure-test": bad_url_spec}),
        pytest.raises(ValueError, match="non-HTTPS"),
    ):
        download_model("insecure-test", models_dir=tmp_path)

    tampered_spec = ModelSpec(
        key="tampered-test",
        task="depth",
        license="MIT",
        url="https://example.invalid/model.onnx",
        filename="tampered.onnx",
        sha256="0" * 64,
        approx_mb=0.1,
        description="Tampered payload test",
    )
    with (
        patch.dict(MODEL_REGISTRY, {"tampered-test": tampered_spec}),
        patch("urllib.request.urlopen", return_value=_FakeResponse(b"corrupt-bytes")),
        pytest.raises(RuntimeError, match="SHA-256 verification failed"),
    ):
        download_model("tampered-test", models_dir=tmp_path)
    assert not (tmp_path / "tampered.onnx").exists()
