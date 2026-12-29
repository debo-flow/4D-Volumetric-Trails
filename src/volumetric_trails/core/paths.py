from __future__ import annotations

import os
import tempfile
from pathlib import Path, PurePosixPath

try:
    from platformdirs import PlatformDirs
except ImportError:  # pragma: no cover
    PlatformDirs = None  # type: ignore[assignment]


def get_app_dirs() -> dict[str, Path]:
    """Return OS-standard cache, data, config, and log directories."""
    if PlatformDirs is not None:
        dirs = PlatformDirs(appname="volumetric-trails", appauthor="debo-flow")
        paths = {
            "cache": Path(dirs.user_cache_dir),
            "data": Path(dirs.user_data_dir),
            "config": Path(dirs.user_config_dir),
            "log": Path(dirs.user_log_dir),
        }
    else:
        base = Path.home() / ".volumetric_trails"
        paths = {k: base / k for k in ("cache", "data", "config", "log")}
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def ensure_confined_path(root: Path, relative: str) -> Path:
    """Resolve user path and block POSIX/Windows traversal, drive letters, NUL & symlinks."""
    if "\x00" in relative:
        raise ValueError("Null byte rejected in path")
    normalized = relative.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise ValueError(f"Absolute or drive-qualified path blocked: {relative!r}")
    parts = PurePosixPath(normalized).parts
    if any(part == ".." for part in parts):
        raise ValueError(f"Path traversal blocked: {relative!r}")
    resolved_root = root.resolve()
    candidate = (resolved_root / Path(*parts)).resolve() if parts else resolved_root
    if not candidate.is_relative_to(resolved_root):
        raise ValueError(f"Symlink or path escape blocked: {relative!r}")
    return candidate


def atomic_write_bytes(target: Path, payload: bytes) -> Path:
    """Atomically write bytes to disk safely across POSIX and Windows."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_text(target: Path, text: str) -> Path:
    """Atomically write UTF-8 text (PEP 686 compliant across Windows/POSIX)."""
    return atomic_write_bytes(target, text.encode("utf-8"))
