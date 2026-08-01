#!/usr/bin/env python3
"""
SeamlessM4T-v2 как HTTP-сервис: STT + TTS + перевод текста.

Грузит модель один раз, висит резидентно на GPU (~4.7 ГБ). Любой проект
обращается по HTTP. Доступ к GPU сериализуется (одна модель = один поток).

Эндпоинты:
  GET  /health                      -> статус + VRAM
  GET  /langs                       -> подсказка по кодам языков
  POST /stt   (multipart file=...)  -> {"text": "..."}        речь -> текст
       form/query: tgt_lang=uzn
  POST /tts   (json)                -> audio/wav              текст -> речь
       {"text": "...", "tgt_lang": "uzn", "src_lang": "uzn", "speaker_id": 0}
  POST /translate (json)            -> {"text": "..."}        текст -> текст
       {"text": "...", "src_lang": "eng", "tgt_lang": "uzn"}

Запуск:
  PATH=$HOME/.local/bin:$PATH ./venv/bin/python seamless_server.py --port 8800
"""
from __future__ import annotations

import argparse
import io
import os
import re
import shutil
import subprocess
import threading
import wave

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

MODEL_ID = "facebook/seamless-m4t-v2-large"
SR = 16000
FFMPEG = shutil.which("ffmpeg") or os.path.expanduser("~/.local/bin/ffmpeg")

app = FastAPI(title="SeamlessM4T-v2 STT/TTS service")

_model = None
_proc = None
_lock = threading.Lock()  # сериализуем доступ к GPU


def _load():
    global _model, _proc
    from transformers import AutoProcessor, SeamlessM4Tv2Model
    print(f"⏳ Загружаю {MODEL_ID} (fp16, cuda)...")
    _proc = AutoProcessor.from_pretrained(MODEL_ID)
    _model = SeamlessM4Tv2Model.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to("cuda").eval()
    print(f"✅ Готово. VRAM: {torch.cuda.memory_allocated()/1e9:.2f} ГБ")


def _decode_audio(raw_bytes: bytes) -> np.ndarray:
    """Любой аудио/видео контейнер -> 16k mono float32 через ffmpeg."""
    p = subprocess.run(
        [FFMPEG, "-y", "-i", "pipe:0", "-ar", str(SR), "-ac", "1",
         "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"],
        input=raw_bytes, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    if not p.stdout:
        raise HTTPException(400, "не удалось декодировать аудио (ffmpeg)")
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _split_sentences(text: str, max_len: int = 200) -> list[str]:
    """Длинный текст -> куски по предложениям (<= max_len симв.), без обрыва слов."""
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    chunks: list[str] = []
    cur = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(cur) + len(p) + 1 <= max_len:
            cur = (cur + " " + p).strip()
            continue
        if cur:
            chunks.append(cur)
            cur = ""
        if len(p) > max_len:  # одно длинное «предложение» — режем по словам
            buf = ""
            for w in p.split():
                if len(buf) + len(w) + 1 <= max_len:
                    buf = (buf + " " + w).strip()
                else:
                    if buf:
                        chunks.append(buf)
                    buf = w
            cur = buf
        else:
            cur = p
    if cur:
        chunks.append(cur)
    return chunks or [text.strip()]


def _to_wav_bytes(wav: np.ndarray, sr: int) -> bytes:
    pcm = np.clip(wav, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


@app.on_event("startup")
def _startup():
    _load()


@app.get("/health")
def health():
    alloc = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    return {"status": "ok" if _model is not None else "loading",
            "model": MODEL_ID, "vram_gb": round(alloc, 2)}


@app.get("/langs")
def langs():
    return {"hint": "коды ISO Seamless: uzn (узбек), rus, eng, kaz, tur, ...",
            "stt_default": "uzn", "tts_default": "uzn"}


@app.post("/stt")
def stt(file: UploadFile = File(...), tgt_lang: str = Form("uzn")):
    raw = file.file.read()
    wav = _decode_audio(raw)
    inputs = _proc(audio=wav, sampling_rate=SR, return_tensors="pt").to("cuda")
    inputs = {k: (v.half() if v.is_floating_point() else v) for k, v in inputs.items()}
    with _lock, torch.inference_mode():
        tok = _model.generate(**inputs, tgt_lang=tgt_lang, generate_speech=False,
                              no_repeat_ngram_size=3, repetition_penalty=1.1)
    seq = tok[0] if isinstance(tok, (tuple, list)) else getattr(tok, "sequences", tok)
    text = _proc.decode(seq.cpu().numpy().squeeze().tolist(), skip_special_tokens=True).strip()
    return {"text": text, "tgt_lang": tgt_lang}


class TTSReq(BaseModel):
    text: str
    tgt_lang: str = "uzn"
    src_lang: str | None = None
    speaker_id: int = 0


@app.post("/tts")
def tts(req: TTSReq):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(400, "пустой text")
    src = req.src_lang or req.tgt_lang
    sr = _model.config.sampling_rate
    gap = np.zeros(int(0.15 * sr), dtype=np.float32)  # пауза между предложениями
    pieces: list[np.ndarray] = []
    with _lock, torch.inference_mode():
        for ch in _split_sentences(text):
            inputs = _proc(text=ch, src_lang=src, return_tensors="pt").to("cuda")
            out = _model.generate(**inputs, tgt_lang=req.tgt_lang, speaker_id=req.speaker_id)
            pieces.append(out[0].cpu().float().numpy().squeeze())
            pieces.append(gap)
    full = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    if full.size == 0:
        raise HTTPException(500, "синтез вернул пустое аудио")
    data = _to_wav_bytes(full, sr)
    return Response(content=data, media_type="audio/wav",
                    headers={"Content-Disposition": "attachment; filename=tts.wav"})


class TransReq(BaseModel):
    text: str
    src_lang: str = "eng"
    tgt_lang: str = "uzn"


@app.post("/translate")
def translate(req: TransReq):
    inputs = _proc(text=req.text, src_lang=req.src_lang, return_tensors="pt").to("cuda")
    with _lock, torch.inference_mode():
        tok = _model.generate(**inputs, tgt_lang=req.tgt_lang, generate_speech=False,
                              no_repeat_ngram_size=3)
    seq = tok[0] if isinstance(tok, (tuple, list)) else getattr(tok, "sequences", tok)
    text = _proc.decode(seq.cpu().numpy().squeeze().tolist(), skip_special_tokens=True).strip()
    return {"text": text, "src_lang": req.src_lang, "tgt_lang": req.tgt_lang}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8800)
    args = ap.parse_args()
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
