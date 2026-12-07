"""分析サービス（FastAPI）。web側からは POST /analyze に音声を送る。

起動: uvicorn main:app --port 8001
"""
from __future__ import annotations

import json
import os
import tempfile
from functools import lru_cache

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from energy import EnergyWeights
from pipeline import analyze
from transcribe import FasterWhisperTranscriber

DEFAULT_MODEL = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
app = FastAPI(title="VoiceDeck Analyzer")


@lru_cache(maxsize=2)
def get_transcriber(model: str) -> FasterWhisperTranscriber:
    return FasterWhisperTranscriber(model)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "default_model": DEFAULT_MODEL}


@app.post("/analyze")
async def analyze_endpoint(
    file: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL),
    weights: str | None = Form(None, description="EnergyWeights のJSON"),
    prompt: str | None = Form(None, description="テーマや固有名詞（文字起こしのヒント）"),
) -> dict:
    w = EnergyWeights.from_dict(json.loads(weights)) if weights else EnergyWeights()
    suffix = os.path.splitext(file.filename or "")[1] or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    try:
        return analyze(path, get_transcriber(model), w, prompt).to_dict()
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    finally:
        os.unlink(path)
