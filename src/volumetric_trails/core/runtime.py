from __future__ import annotations

import multiprocessing as mp
import os
import platform
import signal
import threading
from multiprocessing.context import BaseContext
from pathlib import Path
from types import FrameType


def configure_headless_graphics() -> None:
    """Configure headless EGL/Vulkan Lavapipe before optional Open3D/GL imports."""
    if platform.system() == "Linux" and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        os.environ.setdefault("EGL_PLATFORM", "surfaceless")
        lvp = Path("/usr/share/vulkan/icd.d/lvp_icd.json")
        if lvp.exists():
            os.environ.setdefault("VK_DRIVER_FILES", str(lvp))


def get_spawn_context() -> BaseContext:
    """Always use 'spawn' so Windows, macOS, and Linux Python 3.14+ behave identically."""
    return mp.get_context("spawn")


def is_codespaces() -> bool:
    """Detect execution inside GitHub Codespaces."""
    return os.environ.get("CODESPACES", "").lower() == "true"


def codespaces_public_host(port: int) -> str | None:
    """Return exact forwarded hostname for this Codespace and port, or None."""
    if not is_codespaces():
        return None
    name = os.environ.get("CODESPACE_NAME", "").strip()
    domain = os.environ.get("GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN", "").strip()
    if not name or not domain:
        return None
    return f"{name}-{port}.{domain}"


class ShutdownController:
    """Cross-OS graceful shutdown guard supporting POSIX and Windows C-runtime signals."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self._installed = False

    def install(self) -> None:
        if self._installed or threading.current_thread() is not threading.main_thread():
            return
        candidates: list[int] = [signal.SIGINT, signal.SIGTERM]
        sigbreak = getattr(signal, "SIGBREAK", None)
        if isinstance(sigbreak, int):
            candidates.append(sigbreak)
        for sig in candidates:
            try:
                signal.signal(sig, self._handle)
            except (OSError, ValueError):
                continue
        self._installed = True

    def _handle(self, _signum: int, _frame: FrameType | None) -> None:
        self.event.set()

    @property
    def should_stop(self) -> bool:
        return self.event.is_set()
