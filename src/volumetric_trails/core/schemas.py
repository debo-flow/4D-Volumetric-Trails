from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def default_for(cls, width: int, height: int) -> CameraIntrinsics:
        focal = 0.9 * float(max(width, height))
        return cls(
            fx=focal, fy=focal, cx=width * 0.5, cy=height * 0.5, width=width, height=height
        )

    def as_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass
class CameraPose:
    """Camera-to-world SE(3) pose maintained in CPU float64 for numerical stability."""

    frame_index: int
    rotation: np.ndarray
    translation: np.ndarray

    def as_matrix4(self) -> np.ndarray:
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = self.rotation
        mat[:3, 3] = self.translation
        return mat


@dataclass
class FramePacket:
    index: int
    pts_sec: float
    rgb: np.ndarray


@dataclass
class TrailSlice:
    frame_index: int
    timestamp_sec: float
    points: np.ndarray
    colors: np.ndarray


@dataclass
class PipelineResult:
    output_dir: Path
    manifest_path: Path
    vtr4d_path: Path
    glb_path: Path | None
    video_path: Path | None
    frame_count: int
    total_trail_points: int
    background_points: int
    extra: dict[str, str] = field(default_factory=dict)
