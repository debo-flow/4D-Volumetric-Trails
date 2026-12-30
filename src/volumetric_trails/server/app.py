from __future__ import annotations

import asyncio
import json
import mimetypes
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

from volumetric_trails.backends.models import MODEL_REGISTRY, is_model_cached
from volumetric_trails.core.config import PipelineConfig, resolve_allowed_hosts
from volumetric_trails.core.paths import ensure_confined_path
from volumetric_trails.pipeline.orchestrator import run_pipeline
from volumetric_trails.pipeline.video_io import generate_synthetic_video
from volumetric_trails.server.range_stream import (
    RangeNotSatisfiableError,
    iter_file_slice,
    parse_byte_range,
)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}


def create_viewer_app(
    artifacts_dir: Path,
    port: int = 8000,
    allowed_hosts: list[str] | None = None,
    max_upload_bytes: int = 250 * 1024 * 1024,
) -> FastAPI:
    """Create security-hardened FastAPI Studio with HTTP 206 streaming & Codespaces support."""
    root = artifacts_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="4D Volumetric Trails Studio", docs_url=None, redoc_url=None)

    hosts = allowed_hosts if allowed_hosts is not None else resolve_allowed_hosts(port)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    job_lock = threading.Lock()
    job_state: dict[str, object] = {"running": False, "status": "idle", "logs": []}

    def _append_log(msg: str) -> None:
        with job_lock:
            logs = job_state["logs"]
            if isinstance(logs, list):
                logs.append(msg)

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
            "media-src 'self' blob:; connect-src 'self';"
        )
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/models")
    def api_models() -> JSONResponse:
        return JSONResponse(
            [
                {
                    "key": spec.key,
                    "task": spec.task,
                    "license": spec.license,
                    "approx_mb": spec.approx_mb,
                    "cached": is_model_cached(spec),
                }
                for spec in MODEL_REGISTRY.values()
            ]
        )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=(WEB_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/static/{asset_name}")
    def static_asset(asset_name: str) -> Response:
        try:
            asset = ensure_confined_path(WEB_DIR, asset_name)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Not found") from exc
        if not asset.is_file():
            raise HTTPException(status_code=404, detail="Not found")
        media = mimetypes.guess_type(asset.name)[0] or "application/octet-stream"
        return Response(content=asset.read_bytes(), media_type=media)

    @app.get("/api/status")
    def api_status() -> JSONResponse:
        with job_lock:
            return JSONResponse(
                {
                    "running": job_state["running"],
                    "status": job_state["status"],
                    "logs": list(job_state["logs"]) if isinstance(job_state["logs"], list) else [],
                }
            )

    @app.get("/api/manifest")
    def api_manifest() -> JSONResponse:
        manifest_file = root / "manifest.json"
        if not manifest_file.is_file():
            raise HTTPException(
                status_code=404,
                detail="manifest.json not found. Run demo or upload a video in Pipeline Studio.",
            )
        return JSONResponse(json.loads(manifest_file.read_text(encoding="utf-8")))

    @app.post("/api/demo")
    async def api_run_demo(
        frames: int = Query(default=48, ge=12, le=180),
        smooth_window: int = Query(default=7, ge=3, le=31),
    ) -> JSONResponse:
        with job_lock:
            if job_state["running"]:
                raise HTTPException(status_code=409, detail="Pipeline job already running")
            job_state["running"] = True
            job_state["status"] = "running"
            job_state["logs"] = [f"Generating {frames}-frame synthetic demo..."]

        def _worker() -> None:
            try:
                vid = generate_synthetic_video(root / "synthetic_input.mp4", num_frames=frames)
                cfg = PipelineConfig(
                    max_frames=frames,
                    smoothing_window=smooth_window,
                    resume_checkpoint=False,
                )
                run_pipeline(vid, root, cfg, progress_cb=_append_log)
                with job_lock:
                    job_state["status"] = "completed"
            except Exception as exc:  # pragma: no cover
                _append_log(f"Error: {exc}")
                with job_lock:
                    job_state["status"] = "failed"
            finally:
                with job_lock:
                    job_state["running"] = False

        await asyncio.to_thread(_worker)
        return api_status()

    @app.post("/api/upload")
    async def api_upload_video(
        request: Request,
        filename: str = Query(default="uploaded.mp4"),
        max_frames: int = Query(default=90, ge=12, le=300),
        smooth_window: int = Query(default=7, ge=3, le=31),
    ) -> JSONResponse:
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_VIDEO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported video extension {suffix!r}. "
                    f"Allowed: {sorted(ALLOWED_VIDEO_EXTS)}"
                ),
            )

        with job_lock:
            if job_state["running"]:
                raise HTTPException(status_code=409, detail="Pipeline job already running")
            job_state["running"] = True
            job_state["status"] = "uploading"
            job_state["logs"] = [f"Receiving video stream ({suffix})..."]

        upload_path = root / f"studio_input{suffix}"
        total_bytes = 0
        try:
            with upload_path.open("wb") as fh:
                async for chunk in request.stream():
                    total_bytes += len(chunk)
                    if total_bytes > max_upload_bytes:
                        raise HTTPException(status_code=413, detail="Upload exceeds size limit")
                    fh.write(chunk)
            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="Empty upload payload")

            with job_lock:
                job_state["status"] = "running"
            _append_log(f"Saved {total_bytes / (1024 * 1024):.2f} MB. Reconstructing 4D trails...")

            cfg = PipelineConfig(
                max_frames=max_frames,
                smoothing_window=smooth_window,
                resume_checkpoint=False,
            )
            await asyncio.to_thread(run_pipeline, upload_path, root, cfg, _append_log)
            with job_lock:
                job_state["status"] = "completed"
        except HTTPException:
            upload_path.unlink(missing_ok=True)
            with job_lock:
                job_state["status"] = "failed"
            raise
        except Exception as exc:  # pragma: no cover
            _append_log(f"Error: {exc}")
            with job_lock:
                job_state["status"] = "failed"
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            with job_lock:
                job_state["running"] = False

        return api_status()

    @app.get("/artifacts/{file_path:path}")
    async def serve_artifact(file_path: str, request: Request) -> Response:
        try:
            target = ensure_confined_path(root, file_path)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Artifact not found") from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Artifact not found")

        file_size = target.stat().st_size
        media_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        range_hdr = request.headers.get("range")

        if file_size == 0:
            if range_hdr:
                raise HTTPException(
                    status_code=416,
                    headers={"Content-Range": "bytes */0"},
                    detail="Empty file",
                )
            return Response(
                b"",
                status_code=200,
                media_type=media_type,
                headers={"Accept-Ranges": "bytes", "Content-Length": "0"},
            )

        if not range_hdr:
            return StreamingResponse(
                iter_file_slice(target, 0, file_size - 1),
                status_code=200,
                media_type=media_type,
                headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
            )

        try:
            start, end = parse_byte_range(range_hdr, file_size)
        except RangeNotSatisfiableError as exc:
            raise HTTPException(
                status_code=416,
                headers={"Content-Range": f"bytes */{exc.file_size}"},
                detail=str(exc),
            ) from exc

        return StreamingResponse(
            iter_file_slice(target, start, end),
            status_code=206,
            media_type=media_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Content-Length": str(end - start + 1),
            },
        )

    return app
