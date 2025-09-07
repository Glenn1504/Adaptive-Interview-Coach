from __future__ import annotations
import numpy as np
import cv2
import mediapipe as mp
from dataclasses import dataclass

@dataclass
class PoseFeatures:
    slouch_score: float # 0..1 (1=very slouched)
    movement_var: float # head/body movement variability


class PoseExtractor:
    """MediaPipe-based pose features (fallback if OpenPose unavailable)."""
    def __init__(self):
        self.pose = mp.solutions.pose.Pose(static_image_mode=False)
        
    def extract(self, frame_bgr: np.ndarray) -> PoseFeatures:
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.pose.process(img_rgb)
        if not res.pose_landmarks:
            return PoseFeatures(slouch_score=0.0, movement_var=0.0)
        lm = res.pose_landmarks.landmark
        # Naive slouch proxy: neck-to-hip vertical distance relative to head size
        nose = lm[0]; left_hip = lm[23]; right_hip = lm[24]
        hip_y = (left_hip.y + right_hip.y)/2.0
        slouch = max(0.0, min(1.0, (hip_y - nose.y)))
        # Use nose displacement variance over time (caller smooths externally)
        # Here just return 0; realtime loop will compute movement_var
        return PoseFeatures(slouch_score=float(slouch), movement_var=0.0)