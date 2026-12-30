from __future__ import annotations

import platform
import sys
import zipfile
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskID,
    TextColumn,
    TransferSpeedColumn,
)
from rich.table import Table

from volumetric_trails.backends.device import resolve_compute_profile
from volumetric_trails.backends.models import (
    DEFAULT_MODEL_KEYS,
    MODEL_REGISTRY,
    download_model,
    get_models_dir,
    is_model_cached,
    resolve_cached_models,
)
from volumetric_trails.core.config import PipelineConfig, resolve_allowed_hosts
from volumetric_trails.core.paths import get_app_dirs
from volumetric_trails.core.runtime import codespaces_public_host, is_codespaces
from volumetric_trails.pipeline.orchestrator import run_pipeline
from volumetric_trails.pipeline.video_io import generate_synthetic_video

app = typer.Typer(help="4D Volumetric Trails — Cross-OS 4D Reconstruction & Interactive Studio")
console = Console()


@app.command("download-models")
def download_models(
    models: Annotated[
        str,
        typer.Option(
            help="Preset ('all', 'depth', 'seg') or comma-separated keys from --list",
        ),
    ] = "all",
    force: Annotated[bool, typer.Option("--force", help="Re-download existing files")] = False,
    list_only: Annotated[bool, typer.Option("--list", help="List available ONNX models")] = False,
) -> None:
    """Download SHA-256-verified commercial-safe ONNX depth and segmentation models."""
    models_dir = get_models_dir()
    if list_only:
        table = Table(title=f"Available Commercial-Safe ONNX Models ({models_dir})")
        table.add_column("Key", style="cyan")
        table.add_column("Task")
        table.add_column("License", style="green")
        table.add_column("Size")
        table.add_column("Status")
        for spec in MODEL_REGISTRY.values():
            status = "cached" if is_model_cached(spec, models_dir) else "not downloaded"
            table.add_row(spec.key, spec.task, spec.license, f"{spec.approx_mb:.1f} MB", status)
        console.print(table)
        return

    preset = models.strip().lower()
    if preset == "all":
        keys = list(DEFAULT_MODEL_KEYS)
    elif preset == "depth":
        keys = ["depth-small-q8"]
    elif preset == "seg":
        keys = ["birefnet-lite"]
    else:
        keys = [k.strip() for k in models.split(",") if k.strip()]

    console.print(f"[bold cyan]Model cache directory:[/] {models_dir}")
    for key in keys:
        if key not in MODEL_REGISTRY:
            valid = ", ".join(sorted(MODEL_REGISTRY))
            console.print(f"[bold red]Unknown model key:[/] {key}. Valid: {valid}")
            raise typer.Exit(code=2)
        spec = MODEL_REGISTRY[key]
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            console=console,
        ) as prog:
            task_id = prog.add_task(
                f"{spec.key} ({spec.license})",
                total=int(spec.approx_mb * 1024 * 1024),
            )

            def _cb(
                done: int,
                total: int,
                _prog: Progress = prog,
                _tid: TaskID = task_id,
            ) -> None:
                if total > 0:
                    _prog.update(_tid, total=total, completed=done)
                else:
                    _prog.update(_tid, completed=done)

            out_path = download_model(key, models_dir=models_dir, force=force, progress_cb=_cb)
        console.print(f"[bold green]Verified SHA-256:[/] {out_path.name}")


@app.command()
def doctor(
    prefer_torch: Annotated[bool, typer.Option(help="Probe optional PyTorch accelerator")] = False,
) -> None:
    """Inspect OS, Python, GPU backends, cached ONNX models, and Codespaces readiness."""
    profile = resolve_compute_profile(prefer_torch=prefer_torch)
    dirs = get_app_dirs()
    cached = resolve_cached_models()
    table = Table(title="4D Volumetric Trails — Cross-OS Environment Diagnostics")
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="green")
    table.add_row("OS / Arch", f"{platform.system()} {platform.release()} ({platform.machine()})")
    table.add_row("Python", sys.version.split()[0])
    table.add_row(
        "Compute Backend",
        f"{profile.backend} -> {profile.device} (fp64={profile.supports_fp64})",
    )
    table.add_row("ORT Providers", ", ".join(profile.ort_providers) or "none (numpy fallback)")
    table.add_row("Cache Dir", str(dirs["cache"]))
    depth_status = (
        cached["depth"][0].key if "depth" in cached else "analytical (run download-models)"
    )
    seg_status = (
        cached["segmentation"][0].key
        if "segmentation" in cached
        else "analytical (run download-models)"
    )
    table.add_row("Neural Depth Model", depth_status)
    table.add_row("Neural Seg Model", seg_status)
    table.add_row("GitHub Codespaces", str(is_codespaces()))
    cs_host = codespaces_public_host(8000)
    if cs_host:
        table.add_row("Codespaces Preview URL", f"https://{cs_host}")
    for mod in ("av", "cv2", "trimesh", "fast_simplification", "onnxruntime", "torch", "pycolmap"):
        try:
            m = __import__(mod)
            table.add_row(f"Package: {mod}", str(getattr(m, "__version__", "installed")))
        except ImportError:
            table.add_row(f"Package: {mod}", "optional / not installed")
    console.print(table)


@app.command()
def demo(
    output: Annotated[Path, typer.Option(help="Output directory")] = Path("demo_output"),
    frames: Annotated[int, typer.Option(min=8, max=300, help="Synthetic frame count")] = 48,
    serve_after: Annotated[bool, typer.Option("--serve", help="Start studio after demo")] = False,
    port: Annotated[int, typer.Option(help="Studio HTTP port if --serve is set")] = 8000,
    no_neural: Annotated[bool, typer.Option("--no-neural", help="Use analytical fallback")] = False,
) -> None:
    """Generate a synthetic video, reconstruct 4D trails, and export .vtr4d + .glb + MP4."""
    output.mkdir(parents=True, exist_ok=True)
    input_vid = generate_synthetic_video(output / "synthetic_input.mp4", num_frames=frames)
    cfg = PipelineConfig(
        max_frames=frames,
        resume_checkpoint=False,
        auto_use_cached_models=not no_neural,
    )
    result = run_pipeline(input_vid, output, cfg)
    console.print(
        f"[bold green]Done![/] Frames={result.frame_count} | "
        f"TrailPts={result.total_trail_points} | BgPts={result.background_points}"
    )
    console.print(f"Artifacts written to: {result.output_dir.resolve()}")
    if serve_after:
        serve(data_dir=output, port=port)


@app.command()
def process(
    video: Annotated[Path, typer.Argument(exists=True, readable=True, help="Input video file")],
    output: Annotated[Path, typer.Option(help="Output artifact directory")] = Path("output"),
    max_width: Annotated[int, typer.Option(help="Maximum processing frame width")] = 640,
    max_frames: Annotated[int, typer.Option(help="Maximum frames to reconstruct")] = 180,
    batch_size: Annotated[int, typer.Option(help="Streaming frame batch size")] = 8,
    prefer_torch: Annotated[bool, typer.Option(help="Prefer optional PyTorch GPU")] = False,
    no_resume: Annotated[bool, typer.Option(help="Disable stage checkpoint resume")] = False,
    no_neural: Annotated[bool, typer.Option("--no-neural", help="Use analytical fallback")] = False,
) -> None:
    """Reconstruct 4D volumetric trails from any monocular video."""
    cfg = PipelineConfig(
        batch_size=batch_size,
        max_width=max_width,
        max_frames=max_frames,
        prefer_torch=prefer_torch,
        auto_use_cached_models=not no_neural,
        resume_checkpoint=not no_resume,
    )
    result = run_pipeline(video, output, cfg)
    console.print(f"[bold green]Completed![/] Manifest: {result.manifest_path}")


@app.command()
def serve(
    data_dir: Annotated[
        Path, typer.Option(help="Directory with manifest.json & artifacts")
    ] = Path("demo_output"),
    host: Annotated[str, typer.Option(help="Bind host (127.0.0.1 safe default)")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="HTTP port")] = 8000,
    allow_host: Annotated[
        list[str] | None, typer.Option("--allow-host", help="Extra trusted Host headers")
    ] = None,
) -> None:
    """Launch the hardened FastAPI + offline WebGPU/WebGL2 4D Studio."""
    import uvicorn

    from volumetric_trails.server.app import create_viewer_app

    allowed = resolve_allowed_hosts(port, extra_hosts=allow_host)
    fastapi_app = create_viewer_app(data_dir, port=port, allowed_hosts=allowed)
    cs_host = codespaces_public_host(port)
    if cs_host:
        console.print(f"[bold cyan]GitHub Codespaces URL:[/] https://{cs_host}")
    console.print(f"[bold green]Serving[/] {data_dir.resolve()} on http://{host}:{port}")
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


@app.command("package-zip")
def package_zip(
    source_dir: Annotated[Path, typer.Option(help="Repository directory")] = Path(),
    output_zip: Annotated[Path, typer.Option(help="Destination ZIP file")] = Path(
        "4D-Volumetric-Trails-10of10.zip"
    ),
) -> None:
    """Package the clean repository tree into a deterministic cross-OS ZIP archive."""
    skip = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "demo_output",
        "output",
        "dist",
        "build",
    }
    src_root = source_dir.resolve()
    count = 0
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(src_root.rglob("*")):
            rel = path.relative_to(src_root)
            if (
                any(part in skip for part in rel.parts)
                or path.suffix == ".zip"
                or not path.is_file()
            ):
                continue
            zi = zipfile.ZipInfo(
                f"4D-Volumetric-Trails/{rel.as_posix()}", date_time=(2026, 12, 29, 0, 0, 0)
            )
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o100755 if path.suffix == ".sh" else 0o100644) << 16
            zf.writestr(zi, path.read_bytes())
            count += 1
    console.print(f"[bold green]Packaged[/] {count} files -> {output_zip.resolve()}")
