from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from volumetric_trails.core.schemas import FramePacket


def _resize_bounded(rgb: np.ndarray, max_width: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    if w <= max_width:
        return rgb
    scale = max_width / float(w)
    new_w = max(2, int(round(w * scale)) & ~1)
    new_h = max(2, int(round(h * scale)) & ~1)
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def probe_video_fps(video_path: Path, default_fps: float = 30.0) -> float:
    """Read video FPS safely via PyAV with OpenCV fallback."""
    try:
        import av  # type: ignore[import-not-found]

        av_mod: Any = av
        with av_mod.open(str(video_path)) as container:
            vstream = container.streams.video[0]
            if vstream.average_rate:
                return float(vstream.average_rate)
    except (ImportError, OSError, IndexError, ValueError):
        pass
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        return fps if fps > 0.1 else default_fps
    finally:
        cap.release()


def iter_frame_batches(
    video_path: Path,
    batch_size: int = 8,
    max_width: int = 640,
    max_frames: int = 180,
) -> Iterator[list[FramePacket]]:
    """Stream decoded RGB frames in bounded memory batches (B=8 default)."""
    batch: list[FramePacket] = []
    yielded = 0

    try:
        import av  # type: ignore[import-not-found]

        av_mod: Any = av
        with av_mod.open(str(video_path)) as container:
            vstream = container.streams.video[0]
            fps = float(vstream.average_rate) if vstream.average_rate else 30.0
            for idx, frame in enumerate(container.decode(video=0)):
                if yielded >= max_frames:
                    break
                rgb = _resize_bounded(frame.to_ndarray(format="rgb24"), max_width)
                pts = float(frame.time) if frame.time is not None else idx / fps
                batch.append(FramePacket(index=idx, pts_sec=pts, rgb=rgb))
                yielded += 1
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
            if batch:
                yield batch
            return
    except ImportError:
        pass

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        idx = 0
        while yielded < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = _resize_bounded(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), max_width)
            batch.append(FramePacket(index=idx, pts_sec=idx / fps, rgb=rgb))
            idx += 1
            yielded += 1
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
    finally:
        cap.release()


def generate_synthetic_video(
    output_path: Path,
    width: int = 320,
    height: int = 180,
    num_frames: int = 48,
    fps: float = 24.0,
) -> Path:
    """Generate a deterministic synthetic video (textured studio + orbiting glowing subject)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    yy, xx = np.mgrid[0:height, 0:width]
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    bg[..., 0] = (18 + 20 * np.sin(xx * 0.08) * np.cos(yy * 0.08)).clip(0, 255).astype(np.uint8)
    bg[..., 1] = (22 + 18 * np.cos(xx * 0.05 + yy * 0.05)).clip(0, 255).astype(np.uint8)
    bg[..., 2] = (36 + 24 * np.sin(yy * 0.06)).clip(0, 255).astype(np.uint8)
    for _ in range(90):
        px, py = int(rng.integers(10, width - 10)), int(rng.integers(10, height - 10))
        cv2.rectangle(bg, (px - 2, py - 2), (px + 2, py + 2), (75, 90, 115), -1)

    frames: list[np.ndarray] = []
    for i in range(num_frames):
        t = i / max(1, num_frames - 1)
        shift_x = int(round(6.0 * np.sin(2.0 * np.pi * t)))
        frame = np.roll(bg, shift_x, axis=1).copy()

        cx = int(width * (0.5 + 0.30 * np.sin(2.0 * np.pi * t)))
        cy = int(height * (0.5 + 0.24 * np.sin(4.0 * np.pi * t)))
        radius = int(max(10, min(width, height) * (0.085 + 0.025 * np.cos(2.0 * np.pi * t))))
        color = (
            int(210 + 45 * np.sin(2.0 * np.pi * t)),
            int(110 + 120 * np.cos(2.0 * np.pi * t)),
            int(240 - 90 * t),
        )
        cv2.circle(frame, (cx, cy), radius, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(
            frame, (cx - radius // 3, cy - radius // 3), max(3, radius // 3), (255, 250, 235), -1
        )
        frames.append(frame)

    try:
        import av  # type: ignore[import-not-found]

        av_mod: Any = av
        tmp = output_path.with_suffix(".tmp.mp4")
        with av_mod.open(str(tmp), mode="w", options={"movflags": "+faststart"}) as container:
            stream = container.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
            stream.width = width
            stream.height = height
            stream.pix_fmt = "yuv420p"
            getattr(stream, "codec_context", stream).options = {"crf": "20", "preset": "fast"}
            for idx, fr in enumerate(frames):
                vf = av_mod.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")
                vf.pts = idx
                for pkt in stream.encode(vf):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
        tmp.replace(output_path)
        return output_path
    except (ImportError, OSError, ValueError):
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter.fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        try:
            for fr in frames:
                writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        return output_path
