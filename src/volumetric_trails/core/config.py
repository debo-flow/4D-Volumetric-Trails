from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from volumetric_trails.core.runtime import codespaces_public_host


@dataclass
class PipelineConfig:
    batch_size: int = 8
    max_width: int = 640
    max_frames: int = 180
    trail_window_frames: int = 18
    max_points_per_slice: int = 4000
    voxel_size: float = 0.035
    depth_gradient_threshold: float = 0.25
    mask_erosion_px: int = 2
    smoothing_window: int = 7
    prefer_torch: bool = False
    auto_use_cached_models: bool = True
    depth_model_path: Path | None = None
    depth_model_sha256: str | None = None
    seg_model_path: Path | None = None
    seg_model_sha256: str | None = None
    export_mp4: bool = True
    export_glb: bool = True
    resume_checkpoint: bool = True


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    data_dir: Path = field(default_factory=lambda: Path("demo_output"))
    extra_allowed_hosts: list[str] = field(default_factory=list)
    max_upload_bytes: int = 250 * 1024 * 1024


def resolve_allowed_hosts(port: int, extra_hosts: list[str] | None = None) -> list[str]:
    """Build anti-DNS-rebinding Host allowlist with exact GitHub Codespaces support."""
    hosts = ["127.0.0.1", "localhost", "[::1]", "testserver"]
    cs_host = codespaces_public_host(port)
    if cs_host:
        hosts.append(cs_host)
    if extra_hosts:
        for h in extra_hosts:
            cleaned = h.strip()
            if cleaned and cleaned not in hosts:
                hosts.append(cleaned)
    return hosts
