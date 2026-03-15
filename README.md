# WellnessAI

AI-powered Voice Emotion Detector for health and wellness monitoring. The system records a short voice sample, extracts audio features using Librosa, and predicts emotions such as happy, sad, angry, neutral, fear, or surprise. Built with a FastAPI backend and a vanilla web frontend, it also provides simple wellness suggestions based on detected emotions.

---

## 1. Prerequisites

- **Python 3.10+**
- **Node/npm (optional)** � only if you prefer to serve the frontend with a different tool. The demo uses the Python built-in HTTP server.
- **FFmpeg (optional)** � Librosa can fall back to audioread+FFmpeg for some audio formats. For Chrome recordings converted to WAV in the frontend, it is not required.

## 2. Clone and set up the project

```powershell
git clone https://github.com/Punvesh/WellnessAI.git
cd WellnessAI/emotion-voice-demo
python -m venv .venv
.\.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Tip:** This repository already ignores `.venv/` and compiled artifacts. Keep your virtual environment inside the project for simplicity or point `VIRTUAL_ENV` elsewhere if you prefer.

## 3. Run the FastAPI backend

```powershell
cd backend
uvicorn app:app --reload
```

- The server listens on `http://127.0.0.1:8000`.
- Uploads are evaluated with lightweight heuristics (energy, zero-crossing rate, median pitch) to produce demo-ready emotions and confidence (0.85�0.95 range).
- Health check is available at `GET /`.

## 4. Run the frontend

In a second terminal (while the backend stays running):

```powershell
cd emotion-voice-demo/frontend
python -m http.server 5510
```

- Open `http://127.0.0.1:5510/index.html`.
- Click **Record 3 Seconds** and allow microphone access.
- The page records audio, converts it to WAV client-side, calls the FastAPI `/predict` endpoint, displays an emoji badge, a confidence bar, and wellness suggestions, and speaks the result via the SpeechSynthesis API.

## 5. Demo workflow recap

1. Start backend (`uvicorn app:app --reload`)
2. Start static server (`python -m http.server 5510`)
3. Visit `http://127.0.0.1:5510`, click **Record 3 Seconds**, speak, and wait for the prediction
4. Share the emoji + wellness tips output with your stakeholders

## 6. Project structure

```
emotion-voice-demo/
+-- backend/
�   +-- app.py          # FastAPI app + audio heuristics
�   +-- model.py        # CNN+LSTM definition (for future training)
�   +-- predict.py      # Librosa-based feature extraction helper
+-- frontend/
�   +-- index.html      # UI + JS logic (recording, upload, TTS, tips)
+-- requirements.txt    # Python dependencies
+-- README.md
```

---

### Troubleshooting

- **"Dubious ownership" error:** run `git config --global --add safe.directory D:/wellnessai` (adjust path).
- **Libsndfile errors:** ensure the frontend created a WAV file; refresh and try again. If needed, install FFmpeg so Librosa can decode WebM.
- **Microphone blocked:** check browser permissions or use a secure context (`https://` or `http://localhost`).

Enjoy the demo!
