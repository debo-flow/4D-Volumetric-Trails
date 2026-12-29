from __future__ import annotations

import json
import struct
from pathlib import Path

from volumetric_trails.core.config import PipelineConfig
from volumetric_trails.pipeline.orchestrator import run_pipeline
from volumetric_trails.pipeline.video_io import generate_synthetic_video


def test_synthetic_end_to_end_pipeline_and_glb_spec(tmp_path: Path) -> None:
    vid = generate_synthetic_video(
        tmp_path / "in.mp4", width=160, height=96, num_frames=12, fps=24.0
    )
    out = tmp_path / "out"
    res = run_pipeline(
        vid,
        out,
        PipelineConfig(max_frames=12, max_width=160, export_mp4=True, export_glb=True),
    )

    assert res.frame_count == 12
    assert res.vtr4d_path.is_file()
    assert res.manifest_path.is_file()
    assert res.glb_path is not None and res.glb_path.is_file()
    assert res.video_path is not None and res.video_path.is_file()
    assert res.vtr4d_path.read_bytes()[:4] == b"VTR4"

    glb_bytes = res.glb_path.read_bytes()
    magic, version, total_len = struct.unpack_from("<4sII", glb_bytes, 0)
    assert magic == b"glTF"
    assert version == 2
    assert total_len == len(glb_bytes)
    json_len, json_type = struct.unpack_from("<I4s", glb_bytes, 12)
    assert json_type == b"JSON"
    assert json_len % 4 == 0
    gltf_doc = json.loads(glb_bytes[20 : 20 + json_len].decode("utf-8"))
    assert gltf_doc["asset"]["version"] == "2.0"

    res2 = run_pipeline(
        vid, out, PipelineConfig(max_frames=12, max_width=160, resume_checkpoint=True)
    )
    assert res2.frame_count == 12
