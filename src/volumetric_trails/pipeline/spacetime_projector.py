from __future__ import annotations

import cv2
import numpy as np

from volumetric_trails.core.schemas import CameraIntrinsics, CameraPose, TrailSlice
from volumetric_trails.pipeline.background_reconstructor import CV_TO_GLTF


def project_foreground_slice(
    frame_index: int,
    timestamp_sec: float,
    rgb: np.ndarray,
    depth: np.ndarray,
    fg_mask: np.ndarray,
    pose: CameraPose,
    intrinsics: CameraIntrinsics,
    depth_gradient_threshold: float = 0.25,
) -> TrailSlice:
    """Backproject foreground into glTF Y-up world coordinates with depth-gradient culling."""
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    valid = (
        (fg_mask > 0)
        & np.isfinite(depth)
        & (depth > 0.15)
        & (depth < 10.0)
        & (grad_mag < depth_gradient_threshold * np.maximum(depth, 0.5))
    )
    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        return TrailSlice(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            points=np.empty((0, 3), dtype=np.float32),
            colors=np.empty((0, 3), dtype=np.uint8),
        )

    u = xs.astype(np.float64)
    v = ys.astype(np.float64)
    z = depth[ys, xs].astype(np.float64)
    pts_cam = np.stack(
        [(u - intrinsics.cx) * z / intrinsics.fx, (v - intrinsics.cy) * z / intrinsics.fy, z],
        axis=1,
    )
    pts_world = (pose.rotation @ pts_cam.T).T + pose.translation[None, :]
    pts_gltf = (pts_world @ CV_TO_GLTF).astype(np.float32)
    return TrailSlice(
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
        points=pts_gltf,
        colors=rgb[ys, xs].astype(np.uint8),
    )
