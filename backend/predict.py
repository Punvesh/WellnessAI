"""Audio feature extraction utilities for the demo backend."""
from __future__ import annotations

import io
from typing import Final

import librosa
import numpy as np

MFCC_COUNT: Final[int] = 40
SAMPLE_RATE: Final[int] = 22_050
DURATION: Final[float] = 3.0  # seconds


def extract_features(file_bytes: bytes) -> np.ndarray:
    """Convert raw audio bytes to normalized MFCC features."""
    if not file_bytes:
        raise ValueError("Audio file is empty.")

    with io.BytesIO(file_bytes) as audio_buffer:
        audio_buffer.seek(0)
        audio, sr = librosa.load(audio_buffer, sr=SAMPLE_RATE, duration=DURATION)

    if audio.size == 0:
        raise ValueError("Unable to decode any audio samples.")

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=MFCC_COUNT)
    mfcc_mean = np.mean(mfcc, axis=1)

    normalized = (mfcc_mean - np.mean(mfcc_mean)) / (np.std(mfcc_mean) + 1e-6)
    return normalized.reshape(1, MFCC_COUNT, 1)


__all__ = ["extract_features", "MFCC_COUNT"]
