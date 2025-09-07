from __future__ import annotations
from dataclasses import dataclass

@dataclass
class AudioConfig:
    sample_rate: int = 16000
    chunk_seconds: float = 2.0 # window size for features
    vad_threshold: float = 0.01 # energy-based VAD simple threshold
    wav2vec_model: str = "facebook/wav2vec2-base-960h"

@dataclass
class VideoConfig:
    frame_width: int = 640
    frame_height: int = 480
    fps: int = 24
    pose_backend: str = "mediapipe" # or "openpose"
    face_backend: str = "mediapipe" # or "openface"

@dataclass
class ModelConfig:
    targets: tuple[str, ...] = ("clarity", "engagement", "confidence")
    model_dir: str = "models/checkpoints"

@dataclass
class CoachConfig:
    audio: AudioConfig = AudioConfig()
    video: VideoConfig = VideoConfig()
    model: ModelConfig = ModelConfig()