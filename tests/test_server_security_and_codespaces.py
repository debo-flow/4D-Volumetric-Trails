from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from volumetric_trails.backends.device import verify_model_integrity
from volumetric_trails.core.config import resolve_allowed_hosts
from volumetric_trails.core.paths import ensure_confined_path
from volumetric_trails.server.app import create_viewer_app
from volumetric_trails.server.range_stream import RangeNotSatisfiableError, parse_byte_range


def test_cross_os_path_confinement(tmp_path: Path) -> None:
    safe = ensure_confined_path(tmp_path, "nested/file.txt")
    assert safe.is_relative_to(tmp_path.resolve())
    for attack in (
        "../../etc/passwd",
        "/etc/passwd",
        "..\\..\\windows\\win.ini",
        "C:\\Windows\\win.ini",
        "bad\x00.txt",
    ):
        with pytest.raises(ValueError):
            ensure_confined_path(tmp_path, attack)


def test_pickle_checkpoints_rejected_and_sha256_enforced(tmp_path: Path) -> None:
    bad = tmp_path / "evil.pt"
    bad.write_bytes(b"pickle")
    with pytest.raises(ValueError):
        verify_model_integrity(bad)

    good = tmp_path / "depth.onnx"
    payload = b"safe-onnx-bytes"
    good.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    assert verify_model_integrity(good, expected_sha256=digest) == good
    with pytest.raises(RuntimeError):
        verify_model_integrity(good, expected_sha256="0" * 64)


def test_rfc9110_byte_range_safari_and_edge_cases() -> None:
    assert parse_byte_range("bytes=0-1", 1000) == (0, 1)
    assert parse_byte_range("bytes=500-", 1000) == (500, 999)
    assert parse_byte_range("bytes=-64", 1000) == (936, 999)
    for bad_range, size in [
        ("bytes=1000-1005", 1000),
        ("bytes=0-1", 0),
        ("bytes=-0", 1000),
    ]:
        with pytest.raises(RangeNotSatisfiableError):
            parse_byte_range(bad_range, size)


def test_fastapi_http206_dns_rebinding_and_codespaces_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODESPACES", "true")
    monkeypatch.setenv("CODESPACE_NAME", "demo-space-abc123")
    monkeypatch.setenv("GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN", "app.github.dev")

    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"0123456789abcdef")

    hosts = resolve_allowed_hosts(8000)
    assert "demo-space-abc123-8000.app.github.dev" in hosts

    app = create_viewer_app(tmp_path, port=8000, allowed_hosts=hosts)
    with TestClient(app) as client:
        r_ok = client.get(
            "/health", headers={"Host": "demo-space-abc123-8000.app.github.dev"}
        )
        assert r_ok.status_code == 200

        r_bad_host = client.get("/health", headers={"Host": "evil.attacker.example"})
        assert r_bad_host.status_code == 400

        r_206 = client.get("/artifacts/sample.bin", headers={"Range": "bytes=0-1"})
        assert r_206.status_code == 206
        assert r_206.content == b"01"
        assert r_206.headers["content-range"] == "bytes 0-1/16"

        r_trav = client.get("/artifacts/%2e%2e/%2e%2e/etc/passwd")
        assert r_trav.status_code == 404

        r_demo = client.post("/api/demo?frames=12&smooth_window=5")
        assert r_demo.status_code == 200
        assert r_demo.json()["status"] == "completed"
        assert client.get("/api/manifest").status_code == 200
