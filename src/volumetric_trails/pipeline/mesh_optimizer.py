from __future__ import annotations

from typing import Any

import numpy as np

from volumetric_trails.core.schemas import TrailSlice


def optimize_trail_slice(
    trail_slice: TrailSlice,
    voxel_size: float = 0.035,
    max_points: int = 4000,
) -> TrailSlice:
    """Voxel-downsample and strictly cap per-slice vertices for mobile GPU budgets."""
    pts = trail_slice.points
    cols = trail_slice.colors
    if len(pts) == 0:
        return trail_slice

    quant = np.floor(pts.astype(np.float64) / max(voxel_size, 1e-4)).astype(np.int64)
    _, unique_idx = np.unique(quant, axis=0, return_index=True)
    unique_idx.sort()
    pts_v = pts[unique_idx]
    cols_v = cols[unique_idx]

    if len(pts_v) > max_points:
        step = np.linspace(0, len(pts_v) - 1, max_points, dtype=np.int64)
        pts_v = pts_v[step]
        cols_v = cols_v[step]

    return TrailSlice(
        frame_index=trail_slice.frame_index,
        timestamp_sec=trail_slice.timestamp_sec,
        points=np.ascontiguousarray(pts_v, dtype=np.float32),
        colors=np.ascontiguousarray(cols_v, dtype=np.uint8),
    )


def simplify_triangle_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_reduction: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Quadric simplify via fast-simplification with automatic Win-ARM64 fallback."""
    try:
        import fast_simplification  # type: ignore[import-not-found]

        simplify_fn: Any = fast_simplification.simplify
        res = simplify_fn(
            np.ascontiguousarray(vertices, dtype=np.float64),
            np.ascontiguousarray(faces, dtype=np.int64),
            target_reduction=float(np.clip(target_reduction, 0.0, 0.95)),
        )
        return np.asarray(res[0], dtype=np.float32), np.asarray(res[1], dtype=np.int32)
    except ImportError:
        return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)
