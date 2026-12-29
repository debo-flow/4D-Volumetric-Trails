from __future__ import annotations

import numpy as np

from volumetric_trails.core.schemas import CameraIntrinsics, CameraPose

# OpenCV camera (X right, Y down, Z forward) -> glTF world (X right, Y up, Z backward)
CV_TO_GLTF = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


class VoxelBackgroundReconstructor:
    """Memory-bounded static background fusion via integer voxel hashing (zero Open3D)."""

    def __init__(
        self, voxel_size: float = 0.08, max_voxels: int = 25_000, stride: int = 4
    ) -> None:
        self.voxel_size = max(1e-3, voxel_size)
        self.max_voxels = max_voxels
        self.stride = max(1, stride)
        self._voxels: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, int]] = {}

    def integrate(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        fg_mask: np.ndarray,
        pose: CameraPose,
        intrinsics: CameraIntrinsics,
    ) -> None:
        if len(self._voxels) >= self.max_voxels:
            return
        h, w = depth.shape
        grid_x, grid_y = np.meshgrid(np.arange(0, w, self.stride), np.arange(0, h, self.stride))
        sub_z = depth[grid_y, grid_x]
        valid = (fg_mask[grid_y, grid_x] == 0) & np.isfinite(sub_z) & (sub_z > 0.2) & (sub_z < 12.0)
        if not np.any(valid):
            return

        u = grid_x[valid].astype(np.float64)
        v = grid_y[valid].astype(np.float64)
        z = sub_z[valid].astype(np.float64)
        cols = rgb[grid_y[valid], grid_x[valid]].astype(np.float64)

        pts_cam = np.stack(
            [(u - intrinsics.cx) * z / intrinsics.fx, (v - intrinsics.cy) * z / intrinsics.fy, z],
            axis=1,
        )
        pts_world = (pose.rotation @ pts_cam.T).T + pose.translation[None, :]
        pts_gltf = pts_world @ CV_TO_GLTF

        keys = np.floor(pts_gltf / self.voxel_size).astype(np.int64)
        for idx in range(len(keys)):
            key = (int(keys[idx, 0]), int(keys[idx, 1]), int(keys[idx, 2]))
            if key in self._voxels:
                pos_sum, col_sum, cnt = self._voxels[key]
                self._voxels[key] = (pos_sum + pts_gltf[idx], col_sum + cols[idx], cnt + 1)
            elif len(self._voxels) < self.max_voxels:
                self._voxels[key] = (pts_gltf[idx].copy(), cols[idx].copy(), 1)

    def extract(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._voxels:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)
        n = len(self._voxels)
        pts = np.empty((n, 3), dtype=np.float32)
        cols = np.empty((n, 3), dtype=np.uint8)
        for i, (pos_sum, col_sum, cnt) in enumerate(self._voxels.values()):
            pts[i] = (pos_sum / cnt).astype(np.float32)
            cols[i] = np.clip(col_sum / cnt, 0, 255).astype(np.uint8)
        return pts, cols
