from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from volumetric_trails.core.schemas import TrailSlice


def render_trail_preview_frames(
    slices: list[TrailSlice],
    bg_points: np.ndarray,
    bg_colors: np.ndarray,
    width: int = 640,
    height: int = 360,
    trail_window: int = 18,
) -> list[np.ndarray]:
    """Render 3D volumetric trail preview purely in NumPy/OpenCV (headless across all OSes)."""
    all_pts = [s.points for s in slices if len(s.points) > 0]
    if len(bg_points) > 0:
        all_pts.append(bg_points)
    if all_pts:
        cat = np.concatenate(all_pts, axis=0)
        center = cat.mean(axis=0)
        radius = float(np.maximum(np.linalg.norm(cat - center[None, :], axis=1).max(), 0.5))
    else:
        center = np.zeros(3, dtype=np.float32)
        radius = 1.0

    focal = 1.15 * float(min(width, height))
    frames: list[np.ndarray] = []
    n_slices = max(1, len(slices))

    for i, sl in enumerate(slices):
        canvas = np.full((height, width, 3), (12, 15, 24), dtype=np.uint8)
        angle = 0.45 * np.sin(2.0 * np.pi * (i / n_slices))
        ca, sa = float(np.cos(angle)), float(np.sin(angle))
        rot_y = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float32)

        def _splat(
            pts: np.ndarray,
            cols: np.ndarray,
            alpha: float = 1.0,
            px_size: int = 1,
            *,
            _canvas: np.ndarray = canvas,
            _rot_y: np.ndarray = rot_y,
        ) -> None:
            if len(pts) == 0:
                return
            rel = (pts - center[None, :]) @ _rot_y.T
            z = radius * 2.4 - rel[:, 2]
            ok = z > 0.2
            if not np.any(ok):
                return
            rel = rel[ok]
            z = z[ok]
            c = (cols[ok].astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
            u = np.round(width * 0.5 + focal * rel[:, 0] / z).astype(np.int32)
            v = np.round(height * 0.5 - focal * rel[:, 1] / z).astype(np.int32)
            inb = (u >= px_size) & (u < width - px_size) & (v >= px_size) & (v < height - px_size)
            u, v, c = u[inb], v[inb], c[inb]
            order = np.argsort(-z[inb])
            u, v, c = u[order], v[order], c[order]
            _canvas[v, u] = c
            if px_size >= 2:
                _canvas[v, u + 1] = c
                _canvas[v + 1, u] = c

        _splat(bg_points, bg_colors, alpha=0.45, px_size=1)
        start = max(0, i - trail_window + 1)
        for j in range(start, i + 1):
            age_alpha = 0.22 + 0.78 * ((j - start + 1) / max(1, i - start + 1))
            _splat(slices[j].points, slices[j].colors, alpha=age_alpha, px_size=2 if j == i else 1)

        cv2.putText(
            canvas,
            f"4D Volumetric Trails | Frame {sl.frame_index + 1}/{n_slices}",
            (14, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 232, 255),
            1,
            cv2.LINE_AA,
        )
        frames.append(canvas)
    return frames


def export_browser_safe_mp4(
    frames_rgb: Iterable[np.ndarray],
    output_path: Path,
    fps: float = 24.0,
    crf: int = 20,
) -> Path:
    """Write browser-safe H.264 (yuv420p + faststart) MP4 via PyAV with OpenCV fallback."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp.mp4")

    try:
        import av  # type: ignore[import-not-found]

        av_mod: Any = av
        with av_mod.open(str(tmp_path), mode="w", options={"movflags": "+faststart"}) as container:
            stream: Any = None
            for idx, frame_rgb in enumerate(frames_rgb):
                h, w = frame_rgb.shape[:2]
                if h % 2 or w % 2:
                    frame_rgb = np.pad(frame_rgb, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
                    h, w = frame_rgb.shape[:2]
                if stream is None:
                    rate = Fraction(fps).limit_denominator(10000)
                    stream = container.add_stream("libx264", rate=rate)
                    stream.width = w
                    stream.height = h
                    stream.pix_fmt = "yuv420p"
                    getattr(stream, "codec_context", stream).options = {
                        "crf": str(crf),
                        "preset": "fast",
                        "profile": "high",
                    }
                vf = av_mod.VideoFrame.from_ndarray(np.ascontiguousarray(frame_rgb), format="rgb24")
                vf.pts = idx
                for pkt in stream.encode(vf):
                    container.mux(pkt)
            if stream is not None:
                for pkt in stream.encode():
                    container.mux(pkt)
        tmp_path.replace(output_path)
        return output_path
    except ImportError:
        frame_list = list(frames_rgb)
        if not frame_list:
            raise ValueError("Cannot export empty video") from None
        h, w = frame_list[0].shape[:2]
        writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (w, h))
        try:
            for fr in frame_list:
                writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        tmp_path.replace(output_path)
        return output_path
