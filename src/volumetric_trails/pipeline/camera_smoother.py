from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from volumetric_trails.core.schemas import CameraPose


def smooth_camera_poses(poses: list[CameraPose], window: int = 7) -> list[CameraPose]:
    """Smooth SE(3) trajectories in CPU float64 with hemisphere-aligned quaternions."""
    n = len(poses)
    if n < 3:
        return [CameraPose(p.frame_index, p.rotation.copy(), p.translation.copy()) for p in poses]

    eff_window = min(window if window % 2 == 1 else window + 1, n if n % 2 == 1 else n - 1)
    if eff_window < 3:
        return [CameraPose(p.frame_index, p.rotation.copy(), p.translation.copy()) for p in poses]
    poly = min(2, eff_window - 1)

    translations = np.stack([p.translation.astype(np.float64) for p in poses], axis=0)
    quats = np.stack([Rotation.from_matrix(p.rotation).as_quat() for p in poses], axis=0)

    # Fix quaternion double-cover sign flips (q == -q) before filtering
    for i in range(1, n):
        if float(np.dot(quats[i - 1], quats[i])) < 0.0:
            quats[i] = -quats[i]

    smooth_t = np.asarray(savgol_filter(translations, eff_window, poly, axis=0), dtype=np.float64)
    smooth_q = np.asarray(savgol_filter(quats, eff_window, poly, axis=0), dtype=np.float64)
    smooth_q = smooth_q / np.maximum(np.linalg.norm(smooth_q, axis=1, keepdims=True), 1e-12)

    smoothed: list[CameraPose] = []
    for idx, p in enumerate(poses):
        R = Rotation.from_quat(smooth_q[idx]).as_matrix().astype(np.float64)
        u, _, vt = np.linalg.svd(R)
        R_orth = u @ vt
        if np.linalg.det(R_orth) < 0:
            u[:, -1] *= -1.0
            R_orth = u @ vt
        smoothed.append(CameraPose(p.frame_index, R_orth, np.asarray(smooth_t[idx])))
    return smoothed


def export_float32_matrices(poses: list[CameraPose]) -> np.ndarray:
    """Convert CPU float64 SE(3) poses to contiguous float32 (MPS/WebGPU safe)."""
    if not poses:
        return np.empty((0, 4, 4), dtype=np.float32)
    return np.stack([p.as_matrix4() for p in poses], axis=0).astype(np.float32)
