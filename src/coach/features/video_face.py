from __future__ import annotations
import numpy as np
import cv2
import mediapipe as mp
from dataclasses import dataclass

@dataclass
class FaceFeatures:
    blink_rate_per_min: float
    smile_intensity: float # 0..1


class FaceExtractor:
    """MediaPipe FaceMesh fallback for AU-like signals (OpenFace optional)."""
    def __init__(self):
        self.face = mp.solutions.face_mesh.FaceMesh(static_image_mode=False)
        self._blinks = 0
        self._frames = 0
        self._prev_ratio = None

    @staticmethod
    def _eye_aspect_ratio(lms):
    # Very rough EAR using a few face mesh points
    # Indices chosen approximately for demo; proper mapping recommended
        def dist(a,b):
            return np.linalg.norm(np.array([a.x,a.y]) - np.array([b.x,b.y]))
        left = [33, 160, 158, 133, 153, 144]
        right = [362, 385, 387, 263, 373, 380]
        def ear(idx):
            p = [lms[i] for i in idx]
            vert = dist(p[1],p[5]) + dist(p[2],p[4])
            horiz = dist(p[0],p[3])
            return vert / (2.0*horiz + 1e-6)
        return (ear(left)+ear(right))/2.0

    def extract(self, frame_bgr: np.ndarray, fps: float = 24.0) -> FaceFeatures:
        self._frames += 1
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.face.process(img_rgb)
        blink_rate = 0.0
        smile_intensity = 0.0
        if res.multi_face_landmarks:
            lms = res.multi_face_landmarks[0].landmark
            ear = self._eye_aspect_ratio(lms)
            ratio = ear
            if self._prev_ratio is not None and ratio < 0.18 < self._prev_ratio:
                self._blinks += 1
            self._prev_ratio = ratio
            minutes = max(1e-6, (self._frames / fps) / 60.0)
            blink_rate = float(self._blinks / minutes)
            # Smile proxy: mouth width/height ratio
            i_mouth_left, i_mouth_right = 61, 291
            i_mouth_top, i_mouth_bottom = 13, 14
            def d(a,b): return np.linalg.norm([lms[a].x-lms[b].x, lms[a].y-lms[b].y])
            smile = d(i_mouth_right, i_mouth_left) / (d(i_mouth_top, i_mouth_bottom)+1e-6)
            smile_intensity = float(np.clip((smile-1.2)/0.6, 0.0, 1.0))
        return FaceFeatures(blink_rate_per_min=blink_rate, smile_intensity=smile_intensity)