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


class MonocularDepthEstimator:
    """Cross-OS depth estimator (ONNX Depth-Anything-V2-Small default + analytical fallback)."""

    def __init__(
        self,
        profile: ComputeProfile,
        model_path: Path | None = None,
        expected_sha256: str | None = None,
    ) -> None:
        self.profile = profile
        self._session: Any = None
        self._input_name: str | None = None
        self._input_hw: tuple[int, int] = (518, 518)
        self._input_fp16: bool = False
        self._ref_disp: np.ndarray | None = None

        if model_path is not None and profile.backend == "onnx":
            safe_path = verify_model_integrity(model_path, expected_sha256)
            import onnxruntime as ort  # type: ignore[import-not-found]

            self._session = ort.InferenceSession(
                str(safe_path), providers=list(profile.ort_providers)
            )
            inp_meta = self._session.get_inputs()[0]
            self._input_name = str(inp_meta.name)
            self._input_hw = _resolve_input_hw(inp_meta.shape, (518, 518))
            self._input_fp16 = "float16" in str(getattr(inp_meta, "type", ""))

    @property
    def is_neural(self) -> bool:
        return self._session is not None

    def _infer_raw_disparity(
        self, rgb: np.ndarray, fg_mask: np.ndarray | None = None
    ) -> np.ndarray:
        h, w = rgb.shape[:2]
        if self._session is not None and self._input_name is not None:
            in_h, in_w = self._input_hw
            resized = (
                cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                / 255.0
            )
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            inp = np.transpose((resized - mean) / std, (2, 0, 1))[None, ...]
            if self._input_fp16:
                inp = inp.astype(np.float16)
            out = self._session.run(None, {self._input_name: inp})[0]
            raw_disp = np.asarray(np.squeeze(out), dtype=np.float32)
            d_min = float(raw_disp.min())
            d_max = float(raw_disp.max())
            norm_disp = (raw_disp - d_min) / max(d_max - d_min, 1e-6)
            scaled_disp = 0.15 + 1.15 * norm_disp
            return cv2.resize(scaled_disp, (w, h), interpolation=cv2.INTER_LINEAR).astype(
                np.float32
            )

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        yy = np.linspace(0.22, 0.55, h, dtype=np.float32)[:, None]
        disp = np.broadcast_to(yy, (h, w)).copy() + 0.12 * gray
        if fg_mask is not None and np.any(fg_mask > 0):
            dist = cv2.distanceTransform((fg_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
            max_d = float(dist.max()) or 1.0
            dome = np.sqrt(np.clip(dist / max_d, 0.0, 1.0))
            disp = np.where(fg_mask > 0, 0.72 + 0.32 * dome, disp)
        return np.clip(disp, 0.12, 1.5).astype(np.float32)

    def estimate_depth(self, rgb: np.ndarray, fg_mask: np.ndarray | None = None) -> np.ndarray:
        """Estimate temporally scale/shift-aligned depth map (float32 meters)."""
        disp = self._infer_raw_disparity(rgb, fg_mask=fg_mask)
        if self._ref_disp is not None and self._ref_disp.shape == disp.shape:
            bg_sel = (fg_mask == 0) if fg_mask is not None else np.ones(disp.shape, dtype=bool)
            if int(bg_sel.sum()) > 100:
                x = disp[bg_sel].astype(np.float64)
                y = self._ref_disp[bg_sel].astype(np.float64)
                var_x = float(np.var(x))
                if var_x > 1e-6:
                    scale = float(np.clip(np.cov(x, y, bias=True)[0, 1] / var_x, 0.5, 2.0))
                    shift = float(np.mean(y) - scale * np.mean(x))
                    disp = np.clip(scale * disp + shift, 0.10, 2.0).astype(np.float32)
        if self._ref_disp is None:
            self._ref_disp = disp.copy()
        else:
            self._ref_disp = (0.85 * self._ref_disp + 0.15 * disp).astype(np.float32)
        return (1.0 / np.maximum(disp, 0.10)).astype(np.float32)
