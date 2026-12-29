#!/usr/bin/env python3
"""Cross-OS one-command launcher for Windows, macOS, Linux, and GitHub Codespaces."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    demo_dir = root / "demo_output"
    manifest = demo_dir / "manifest.json"
    if not manifest.is_file():
        subprocess.run(
            [sys.executable, "-m", "volumetric_trails", "demo", "--output", str(demo_dir)],
            check=True,
        )
    subprocess.run(
        [sys.executable, "-m", "volumetric_trails", "serve", "--data-dir", str(demo_dir)],
        check=True,
    )


if __name__ == "__main__":
    main()
