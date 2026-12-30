from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from volumetric_trails.backends.device import resolve_compute_profile
from volumetric_trails.backends.models import auto_wire_cached_models
from volumetric_trails.core.config import PipelineConfig
from volumetric_trails.core.paths import atomic_write_text
from volumetric_trails.core.runtime import ShutdownController, configure_headless_graphics
from volumetric_trails.core.schemas import CameraIntrinsics, CameraPose, PipelineResult, TrailSlice
from volumetric_trails.pipeline.background_reconstructor import VoxelBackgroundReconstructor
from volumetric_trails.pipeline.camera_smoother import smooth_camera_poses
from volumetric_trails.pipeline.camera_tracker import MaskedVisualOdometryTracker
from volumetric_trails.pipeline.depth_estimator import MonocularDepthEstimator
from volumetric_trails.pipeline.mesh_optimizer import optimize_trail_slice
from volumetric_trails.pipeline.packager_4d import (
    export_gltf_glb,
    export_quantized_vtr4d,
    write_scene_manifest,
)
from volumetric_trails.pipeline.spacetime_projector import project_foreground_slice
from volumetric_trails.pipeline.subject_segmenter import SubjectSegmenter
from volumetric_trails.pipeline.video_exporter import (
    export_browser_safe_mp4,
    render_trail_preview_frames,
)
from volumetric_trails.pipeline.video_io import iter_frame_batches, probe_video_fps


def run_pipeline(
    video_path: Path,
    output_dir: Path,
    config: PipelineConfig | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> PipelineResult:
    """Run the complete memory-bounded streaming 4D volumetric trails pipeline."""
    cfg = auto_wire_cached_models(config or PipelineConfig())
    configure_headless_graphics()
    shutdown = ShutdownController()
    shutdown.install()

    def _log(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / ".checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    profile = resolve_compute_profile(prefer_torch=cfg.prefer_torch)
    fps = probe_video_fps(video_path)

    segmenter = SubjectSegmenter(
        profile=profile,
        erosion_px=cfg.mask_erosion_px,
        model_path=cfg.seg_model_path,
        expected_sha256=cfg.seg_model_sha256,
    )
    depth_est = MonocularDepthEstimator(
        profile=profile,
        model_path=cfg.depth_model_path,
        expected_sha256=cfg.depth_model_sha256,
    )
    depth_mode = (
        cfg.depth_model_path.name
        if depth_est.is_neural and cfg.depth_model_path
        else "analytical"
    )
    seg_mode = (
        cfg.seg_model_path.name
        if segmenter.is_neural and cfg.seg_model_path
        else "analytical"
    )
    _log(
        f"Backend: {profile.backend} ({profile.device}) | "
        f"Depth: {depth_mode} | Seg: {seg_mode} | Input FPS: {fps:.2f}"
    )

    intrinsics: CameraIntrinsics | None = None
    tracker: MaskedVisualOdometryTracker | None = None
    raw_poses: list[CameraPose] = []
    frame_meta: list[tuple[int, float]] = []

    _log("Stage 1/3: Streaming video decode, segmentation, depth & camera tracking...")
    for batch in iter_frame_batches(
        video_path,
        batch_size=cfg.batch_size,
        max_width=cfg.max_width,
        max_frames=cfg.max_frames,
    ):
        if shutdown.should_stop:
            break
        for pkt in batch:
            h, w = pkt.rgb.shape[:2]
            if intrinsics is None:
                intrinsics = CameraIntrinsics.default_for(w, h)
                tracker = MaskedVisualOdometryTracker(intrinsics)

            ckpt_file = ckpt_dir / f"frame_{pkt.index:05d}.npz"
            if cfg.resume_checkpoint and ckpt_file.is_file():
                with np.load(ckpt_file, allow_pickle=False) as cached:
                    pose = CameraPose(
                        pkt.index,
                        cached["R"].astype(np.float64),
                        cached["t"].astype(np.float64),
                    )
            else:
                mask = segmenter.segment(pkt.rgb)
                depth = depth_est.estimate_depth(pkt.rgb, fg_mask=mask)
                assert tracker is not None
                pose = tracker.update(pkt.index, pkt.rgb, fg_mask=mask)
                depth_u16 = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
                np.savez_compressed(
                    ckpt_file,
                    rgb=pkt.rgb,
                    depth_mm=depth_u16,
                    mask=mask,
                    R=pose.rotation,
                    t=pose.translation,
                )

            raw_poses.append(pose)
            frame_meta.append((pkt.index, pkt.pts_sec))

    if intrinsics is None or not raw_poses:
        raise RuntimeError(f"No video frames decoded from {video_path}")

    _log(f"Stage 2/3: Smoothing {len(raw_poses)} SE(3) poses & projecting 4D trails...")
    smooth_poses = smooth_camera_poses(raw_poses, window=cfg.smoothing_window)

    bg_recon = VoxelBackgroundReconstructor(voxel_size=max(cfg.voxel_size * 2.0, 0.06))
    slices: list[TrailSlice] = []

    for pose, (f_idx, pts_sec) in zip(smooth_poses, frame_meta, strict=True):
        if shutdown.should_stop:
            break
        with np.load(ckpt_dir / f"frame_{f_idx:05d}.npz", allow_pickle=False) as cached:
            rgb = cached["rgb"]
            depth = cached["depth_mm"].astype(np.float32) / 1000.0
            mask = cached["mask"]

        bg_recon.integrate(rgb, depth, mask, pose, intrinsics)
        raw_slice = project_foreground_slice(
            frame_index=f_idx,
            timestamp_sec=pts_sec,
            rgb=rgb,
            depth=depth,
            fg_mask=mask,
            pose=pose,
            intrinsics=intrinsics,
            depth_gradient_threshold=cfg.depth_gradient_threshold,
        )
        slices.append(
            optimize_trail_slice(
                raw_slice,
                voxel_size=cfg.voxel_size,
                max_points=cfg.max_points_per_slice,
            )
        )

    bg_points, bg_colors = bg_recon.extract()

    _log("Stage 3/3: Packing quantized .vtr4d, glTF 2.0 .glb & H.264 showcase MP4...")
    vtr4d_path = output_dir / "trail_4d.vtr4d"
    vtr_meta = export_quantized_vtr4d(slices, bg_points, bg_colors, vtr4d_path)

    glb_path: Path | None = None
    if cfg.export_glb:
        glb_path = export_gltf_glb(slices, bg_points, bg_colors, output_dir / "scene_4d.glb")

    video_out: Path | None = None
    if cfg.export_mp4 and slices:
        preview_frames = render_trail_preview_frames(
            slices, bg_points, bg_colors, trail_window=cfg.trail_window_frames
        )
        video_out = export_browser_safe_mp4(preview_frames, output_dir / "preview_4d.mp4", fps=fps)

    manifest = {
        "schema_version": "5.1.0",
        "backend": {"kind": profile.backend, "device": profile.device},
        "models": {"depth": depth_mode, "segmentation": seg_mode},
        "fps": round(fps, 3),
        "trail_window_frames": cfg.trail_window_frames,
        "vtr4d": vtr_meta,
        "glb_file": glb_path.name if glb_path else None,
        "video_file": video_out.name if video_out else None,
    }
    manifest_path = write_scene_manifest(manifest, output_dir / "manifest.json")
    atomic_write_text(
        output_dir / "pipeline_summary.json",
        json.dumps({"status": "completed", "frames": len(slices)}, indent=2) + "\n",
    )
    _log(f"Completed: {len(slices)} frames, {vtr_meta['trail_points']} trail points.")

    return PipelineResult(
        output_dir=output_dir,
        manifest_path=manifest_path,
        vtr4d_path=vtr4d_path,
        glb_path=glb_path,
        video_path=video_out,
        frame_count=len(slices),
        total_trail_points=int(vtr_meta["trail_points"]),
        background_points=int(vtr_meta["background_points"]),
        extra={"depth_model": depth_mode, "seg_model": seg_mode},
    )
