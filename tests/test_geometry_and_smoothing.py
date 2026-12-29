from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from volumetric_trails.core.schemas import CameraIntrinsics, CameraPose
from volumetric_trails.pipeline.camera_smoother import (
    export_float32_matrices,
    smooth_camera_poses,
)
from volumetric_trails.pipeline.mesh_optimizer import optimize_trail_slice
from volumetric_trails.pipeline.spacetime_projector import project_foreground_slice


def test_camera_smoother_preserves_so3_and_mps_float32() -> None:
    rng = np.random.default_rng(7)
    poses = []
    for i in range(15):
        rot = Rotation.from_euler("xyz", [0.05 * i, 0.02 * np.sin(i), 0.01 * i]).as_matrix()
        t = np.array([0.05 * i, 0.01 * rng.normal(), 0.02 * i], dtype=np.float64)
        poses.append(CameraPose(i, rot, t))

    smoothed = smooth_camera_poses(poses, window=7)
    assert len(smoothed) == len(poses)
    for p in smoothed:
        assert p.rotation.dtype == np.float64
        assert np.allclose(p.rotation.T @ p.rotation, np.eye(3), atol=1e-6)
        assert abs(np.linalg.det(p.rotation) - 1.0) < 1e-6

    mats = export_float32_matrices(smoothed)
    assert mats.dtype == np.float32
    assert mats.shape == (15, 4, 4)


def test_spacetime_projector_handedness_and_optimizer_cap() -> None:
    intr = CameraIntrinsics.default_for(64, 48)
    rgb = np.full((48, 64, 3), 180, dtype=np.uint8)
    depth = np.full((48, 64), 2.0, dtype=np.float32)
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[10:38, 16:48] = 255
    pose = CameraPose(0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))

    sl = project_foreground_slice(0, 0.0, rgb, depth, mask, pose, intr)
    assert len(sl.points) > 100
    assert float(sl.points[:, 2].mean()) < -1.5

    opt = optimize_trail_slice(sl, voxel_size=0.01, max_points=64)
    assert len(opt.points) <= 64
    assert opt.points.dtype == np.float32
