from __future__ import annotations
import numpy as np
import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import torch
from dataclasses import dataclass
from ..config import AudioConfig

_FILLERS = {"uh", "um", "erm", "uhm", "like", "you know"}

@dataclass
class AudioFeatures:
    rms: float
    pitch_mean: float
    pitch_std: float
    speech_rate_wpm: float
    filler_rate_per_min: float


class AudioFeatureExtractor:
    def __init__(self, cfg: AudioConfig):
        self.cfg = cfg
        # Load wav2vec2 for transcription (CPU ok; slow but fine on short clips)
        self.processor = Wav2Vec2Processor.from_pretrained(cfg.wav2vec_model)
        self.model = Wav2Vec2ForCTC.from_pretrained(cfg.wav2vec_model)
        self.model.eval()

    def _prosody(self, y: np.ndarray, sr: int) -> tuple[float, float, float, float]:
        # Root-mean-square energy
        rms = float(np.sqrt(np.mean(y**2)))
        # Pitch via librosa yin
        f0 = librosa.yin(y, fmin=50, fmax=500, sr=sr)
        f0 = f0[~np.isnan(f0)] if f0 is not None else np.array([])
        pitch_mean = float(np.mean(f0)) if f0.size else 0.0
        pitch_std = float(np.std(f0)) if f0.size else 0.0
        # Speech rate (rough): syllable proxy using energy peaks
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        peaks = librosa.util.peak_pick(onset_env, 3,3,3,3,0.5,5)
        duration_min = max(1e-6, len(y)/sr/60.0)
        speech_rate_wpm = float(len(peaks) / duration_min)
        return rms, pitch_mean, pitch_std, speech_rate_wpm

    def _transcribe(self, y: np.ndarray, sr: int) -> str:
        # Resample to cfg.sample_rate
        if sr != self.cfg.sample_rate:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.cfg.sample_rate)
            sr = self.cfg.sample_rate
        input_values = self.processor(y, sampling_rate=sr, return_tensors="pt", padding="longest").input_values
        with torch.no_grad():
            logits = self.model(input_values).logits
        pred_ids = torch.argmax(logits, dim=-1)
        text = self.processor.decode(pred_ids[0])
        return text.lower()

    def _filler_rate(self, text: str, duration_min: float) -> float:
        tokens = [t.strip(".,!? ") for t in text.split()]
        fillers = sum(t in _FILLERS for t in tokens)
        return float(fillers / max(1e-6, duration_min))

    def extract(self, y: np.ndarray, sr: int) -> AudioFeatures:
        dur_min = len(y)/sr/60.0
        rms, p_mean, p_std, wpm = self._prosody(y, sr)
        text = self._transcribe(y, sr)
        filler_rate = self._filler_rate(text, dur_min)
        return AudioFeatures(rms=rms, pitch_mean=p_mean, pitch_std=p_std, speech_rate_wpm=wpm, filler_rate_per_min=filler_rate)