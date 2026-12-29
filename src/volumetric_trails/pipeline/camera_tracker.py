from __future__ import annotations

import cv2
import numpy as np

from volumetric_trails.core.schemas import CameraIntrinsics, CameraPose


class MaskedVisualOdometryTracker:
    """Cross-OS monocular camera tracker masking moving foreground subjects."""

    def __init__(self, intrinsics: CameraIntrinsics, translation_scale: float = 0.04) -> None:
        self.intrinsics = intrinsics
        self.K = intrinsics.as_matrix()
        self.translation_scale = translation_scale
        self._orb = cv2.ORB.create(nfeatures=800)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._prev_kp: list[cv2.KeyPoint] | None = None
        self._prev_des: np.ndarray | None = None
        self._R = np.eye(3, dtype=np.float64)
        self._t = np.zeros(3, dtype=np.float64)

    def update(
        self, frame_index: int, rgb: np.ndarray, fg_mask: np.ndarray | None = None
    ) -> CameraPose:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        bg_mask = (
            ((fg_mask == 0).astype(np.uint8) * 255)
            if fg_mask is not None
            else np.full(gray.shape, 255, dtype=np.uint8)
        )

        kp, des = self._orb.detectAndCompute(gray, bg_mask)
        if (
            self._prev_des is not None
            and des is not None
            and self._prev_kp is not None
            and len(kp) >= 12
            and len(self._prev_kp) >= 12
        ):
            matches = sorted(
                self._matcher.match(self._prev_des, des), key=lambda m: m.distance
            )[:160]
            if len(matches) >= 10:
                pts1 = np.array([self._prev_kp[m.queryIdx].pt for m in matches], dtype=np.float64)
                pts2 = np.array([kp[m.trainIdx].pt for m in matches], dtype=np.float64)
                disp = float(np.median(np.linalg.norm(pts2 - pts1, axis=1)))
                if disp > 0.35:
                    E, inliers = cv2.findEssentialMat(
                        pts1, pts2, self.K, method=cv2.RANSAC, prob=0.995, threshold=1.5
                    )
                    if (
                        E is not None
                        and E.shape == (3, 3)
                        and inliers is not None
                        and int(inliers.sum()) >= 8
                    ):
                        n_ok, R_rel, t_rel, _ = cv2.recoverPose(
                            E, pts1, pts2, self.K, mask=inliers
                        )
                        if n_ok >= 8:
                            step = min(self.translation_scale, disp * 0.004)
                            self._t = self._t + (self._R @ t_rel.reshape(3)) * step
                            self._R = R_rel @ self._R
                            u, _, vt = np.linalg.svd(self._R)
                            R_orth = u @ vt
                            if np.linalg.det(R_orth) < 0:
                                u[:, -1] *= -1.0
                                R_orth = u @ vt
                            self._R = R_orth

        self._prev_kp = list(kp)
        self._prev_des = des
        return CameraPose(
            frame_index=frame_index,
            rotation=self._R.copy(),
            translation=self._t.copy(),
        )
