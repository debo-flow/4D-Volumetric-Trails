from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from volumetric_trails.backends.device import ComputeProfile, verify_model_integrity


def _resolve_input_hw(shape: Any, default_hw: tuple[int, int]) -> tuple[int, int]:
    if isinstance(shape, (list, tuple)) and len(shape) >= 4:
        h_dim, w_dim = shape[2], shape[3]
        if isinstance(h_dim, int) and isinstance(w_dim, int) and h_dim > 0 and w_dim > 0:
            return h_dim, w_dim
    return default_hw


class SubjectSegmenter:
    """Subject mask extractor (BiRefNet-Lite MIT ONNX + adaptive salience fallback)."""

    def __init__(
        self,
        profile: ComputeProfile,
        erosion_px: int = 2,
        model_path: Path | None = None,
        expected_sha256: str | None = None,
    ) -> None:
        self.profile = profile
        self.erosion_px = max(0, erosion_px)
        self._session: Any = None
        self._input_name: str | None = None
        self._input_hw: tuple[int, int] = (1024, 1024)
        self._input_fp16: bool = False
        self._bg_acc: np.ndarray | None = None

        if model_path is not None and profile.backend == "onnx":
            safe_path = verify_model_integrity(model_path, expected_sha256)
            import onnxruntime as ort  # type: ignore[import-not-found]

            self._session = ort.InferenceSession(
                str(safe_path), providers=list(profile.ort_providers)
            )
            inp_meta = self._session.get_inputs()[0]
            self._input_name = str(inp_meta.name)
            self._input_hw = _resolve_input_hw(inp_meta.shape, (1024, 1024))
            self._input_fp16 = "float16" in str(getattr(inp_meta, "type", ""))

    @property
    def is_neural(self) -> bool:
        return self._session is not None

    def segment(self, rgb: np.ndarray) -> np.ndarray:
        """Return binary foreground mask (H, W) uint8 in {0, 255}."""
        h, w = rgb.shape[:2]
        if self._session is not None and self._input_name is not None:
            in_h, in_w = self._input_hw
            resized = (
                cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                / 255.0
            )
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            inp = np.transpose((resized - mean) / std, (2, 0, 1))[None, ...]
            if self._input_fp16:
                inp = inp.astype(np.float16)
            raw = self._session.run(None, {self._input_name: inp})[-1]
            logits = np.asarray(np.squeeze(raw), dtype=np.float32)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
            mask = (
                cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
            ).astype(np.uint8) * 255
        else:
            f_rgb = rgb.astype(np.float32)
            if self._bg_acc is None:
                med = np.median(f_rgb.reshape(-1, 3), axis=0)[None, None, :]
                self._bg_acc = med * np.ones_like(f_rgb)
            diff = np.linalg.norm(f_rgb - self._bg_acc, axis=2)
            thresh = max(35.0, float(np.percentile(diff, 92)))
            mask = (diff > thresh).astype(np.uint8) * 255
            bg_only = (mask == 0)[..., None]
            self._bg_acc = np.where(bg_only, 0.92 * self._bg_acc + 0.08 * f_rgb, self._bg_acc)

        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        if self.erosion_px > 0:
            k = 2 * self.erosion_px + 1
            kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            mask = cv2.erode(mask, kernel_erode, iterations=1)
        return mask
