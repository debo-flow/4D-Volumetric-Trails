from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from volumetric_trails.core.paths import atomic_write_bytes, atomic_write_text
from volumetric_trails.core.schemas import TrailSlice

VTR4D_MAGIC = b"VTR4"
VTR4D_VERSION = 1


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def export_quantized_vtr4d(
    slices: list[TrailSlice],
    bg_points: np.ndarray,
    bg_colors: np.ndarray,
    output_path: Path,
) -> dict:
    """Pack 4D trails into quantized binary .vtr4d (12 B/point: i16 xyz + u8 rgba + u16 frame)."""
    all_pts = [s.points for s in slices if len(s.points) > 0]
    if len(bg_points) > 0:
        all_pts.append(bg_points)

    if all_pts:
        cat = np.concatenate(all_pts, axis=0)
        bmin = cat.min(axis=0).astype(np.float32)
        bmax = cat.max(axis=0).astype(np.float32)
    else:
        bmin = np.array([-1.0, -1.0, -1.0], dtype=np.float32)
        bmax = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    span = np.maximum(bmax - bmin, 1e-4).astype(np.float32)

    rec_dtype = np.dtype(
        [
            ("x", "<i2"),
            ("y", "<i2"),
            ("z", "<i2"),
            ("r", "u1"),
            ("g", "u1"),
            ("b", "u1"),
            ("a", "u1"),
            ("f", "<u2"),
        ]
    )

    def _pack_cloud(pts: np.ndarray, cols: np.ndarray, frame_id: int) -> bytes:
        if len(pts) == 0:
            return b""
        norm = np.clip((pts - bmin[None, :]) / span[None, :], 0.0, 1.0)
        qxyz = np.round(norm * 65535.0 - 32768.0).astype("<i2")
        buf = np.empty(len(pts), dtype=rec_dtype)
        buf["x"], buf["y"], buf["z"] = qxyz[:, 0], qxyz[:, 1], qxyz[:, 2]
        buf["r"], buf["g"], buf["b"], buf["a"] = cols[:, 0], cols[:, 1], cols[:, 2], 255
        buf["f"] = np.uint16(min(frame_id, 65535))
        return buf.tobytes()

    chunks: list[bytes] = [_pack_cloud(bg_points, bg_colors, 65535)]
    slice_meta = []
    trail_total = 0
    for s in slices:
        chunks.append(_pack_cloud(s.points, s.colors, s.frame_index))
        slice_meta.append(
            {"frame": s.frame_index, "t": round(s.timestamp_sec, 4), "count": int(len(s.points))}
        )
        trail_total += int(len(s.points))

    header = struct.pack(
        "<4sHHII6f",
        VTR4D_MAGIC,
        VTR4D_VERSION,
        12,
        int(len(bg_points)),
        int(trail_total),
        float(bmin[0]),
        float(bmin[1]),
        float(bmin[2]),
        float(span[0]),
        float(span[1]),
        float(span[2]),
    )
    payload = header + b"".join(chunks)
    atomic_write_bytes(output_path, payload)

    return {
        "format": "vtr4d-v1",
        "file": output_path.name,
        "bytes": len(payload),
        "stride_bytes": 12,
        "bbox_min": [round(float(x), 5) for x in bmin],
        "bbox_span": [round(float(x), 5) for x in span],
        "background_points": int(len(bg_points)),
        "trail_points": int(trail_total),
        "frame_count": len(slices),
        "slices": slice_meta,
    }


def export_gltf_glb(
    slices: list[TrailSlice],
    bg_points: np.ndarray,
    bg_colors: np.ndarray,
    output_path: Path,
) -> Path:
    """Write a spec-compliant binary glTF 2.0 (.glb) point-cloud scene."""
    pts_list = [s.points for s in slices if len(s.points) > 0]
    col_list = [s.colors for s in slices if len(s.colors) > 0]
    if len(bg_points) > 0:
        pts_list.insert(0, bg_points)
        col_list.insert(0, bg_colors)

    if pts_list:
        pts = np.ascontiguousarray(np.concatenate(pts_list, axis=0), dtype="<f4")
        cols = np.ascontiguousarray(np.concatenate(col_list, axis=0), dtype=np.uint8)
    else:
        pts = np.zeros((1, 3), dtype="<f4")
        cols = np.full((1, 3), 200, dtype=np.uint8)

    pos_bytes = _pad4(pts.tobytes())
    col_bytes = _pad4(cols.tobytes())
    bin_blob = pos_bytes + col_bytes

    gltf_doc = {
        "asset": {"version": "2.0", "generator": "volumetric-trails 5.0.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "VolumetricTrails4D"}],
        "meshes": [
            {
                "name": "TrailPointCloud",
                "primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "mode": 0}],
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pts.tobytes()), "target": 34962},
            {
                "buffer": 0,
                "byteOffset": len(pos_bytes),
                "byteLength": len(cols.tobytes()),
                "target": 34962,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(len(pts)),
                "type": "VEC3",
                "min": [float(x) for x in pts.min(axis=0)],
                "max": [float(x) for x in pts.max(axis=0)],
            },
            {
                "bufferView": 1,
                "componentType": 5121,
                "normalized": True,
                "count": int(len(cols)),
                "type": "VEC3",
            },
        ],
    }

    json_bytes = _pad4(json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8"), b" ")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    glb = (
        struct.pack("<4sII", b"glTF", 2, total_len)
        + struct.pack("<I4s", len(json_bytes), b"JSON")
        + json_bytes
        + struct.pack("<I4s", len(bin_blob), b"BIN\x00")
        + bin_blob
    )
    return atomic_write_bytes(output_path, glb)


def write_scene_manifest(manifest: dict, output_path: Path) -> Path:
    return atomic_write_text(output_path, json.dumps(manifest, indent=2) + "\n")
