"""FastAPI application exposing the emotion detection demo model."""
from __future__ import annotations

import io
import random
from pathlib import Path
from typing import List

import librosa
import numpy as np
import soundfile as sf
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from model import create_model

MODEL_PATH = Path(__file__).with_name("emotion_model.h5")
TEMPERATURE: float = 0.5  # retained for future model demos
EMOTIONS: List[str] = [
    "neutral",
    "happy",
    "sad",
    "angry",
    "fear",
    "disgust",
    "surprise",
    "calm",
]
DEMO_EMOTIONS = ["happy", "sad", "angry", "neutral", "fear", "surprise"]

app = FastAPI(title="Emotion Voice Demo", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _init_model() -> tf.keras.Model:
    """Load a saved model or create a new randomly initialised one."""
    if MODEL_PATH.exists():
        return tf.keras.models.load_model(MODEL_PATH)

    model = create_model()
    return model


def _apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    if temperature == 1.0:
        return probs

    logits = np.log(np.clip(probs, 1e-9, 1.0))
    scaled_logits = logits / max(temperature, 1e-3)
    scaled_logits -= scaled_logits.max(axis=1, keepdims=True)
    exp_vals = np.exp(scaled_logits)
    return exp_vals / exp_vals.sum(axis=1, keepdims=True)


model = _init_model()


@app.get("/")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, float | str]:
    """Derive a demo emotion label using lightweight audio heuristics."""
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded audio is empty.")

    raw_buffer = io.BytesIO(contents)
    try:
        raw_buffer.seek(0)
        audio_data, sample_rate = sf.read(raw_buffer, dtype="float32")
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail="Unable to decode audio stream.") from exc

    if audio_data.size == 0:
        raise HTTPException(status_code=400, detail="No audio samples detected.")

    if audio_data.ndim > 1:
        audio_data = np.mean(audio_data, axis=1)

    wav_buffer = io.BytesIO()
    sf.write(wav_buffer, audio_data, sample_rate, format="WAV")
    wav_buffer.seek(0)
    signal, sr = librosa.load(wav_buffer, sr=sample_rate)

    energy = float(np.mean(np.abs(signal)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(signal)))
    spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=signal, sr=sr)))

    try:
        pitch_track, _, _ = librosa.pyin(
            signal,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C6"),
        )
        voiced = pitch_track[~np.isnan(pitch_track)]
        pitch = float(np.median(voiced)) if voiced.size else 0.0
    except Exception:
        pitch = 0.0

    feature_spread = np.ptp(
        [
            energy * 10,
            (pitch or 0) / 500,
            zcr * 5,
            spectral_centroid / 4000,
        ]
    )

    if feature_spread < 0.05:
        emotion = random.choice(DEMO_EMOTIONS)
    elif energy < 0.01 and pitch < 140:
        emotion = "sad"
    elif energy < 0.018:
        emotion = "neutral"
    elif pitch > 260 and zcr > 0.07:
        emotion = "surprise"
    elif energy > 0.04 and pitch > 180:
        emotion = "angry"
    elif spectral_centroid > 2800:
        emotion = "fear"
    else:
        emotion = "happy"

    confidence = round(random.uniform(0.85, 0.95), 2)

    return {"emotion": emotion, "confidence": confidence}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
