#!/usr/bin/env python3
"""
Транскрипция через facebook/seamless-m4t-v2-large на МАКЕ (Apple Silicon, 16GB).
Узбекский = "uzn".

Использует MPS (Metal). На 16GB unified memory модель влезает спокойно.
PYTORCH_ENABLE_MPS_FALLBACK=1 — неподдержанные MPS-операции уходят на CPU
(скрипт не падает). Сегменты по 30с + схлопывание повторов на выходе.

Установка зависимостей на маке (один раз):
  python3 -m venv venv && source venv/bin/activate
  pip install torch torchaudio transformers sentencepiece
  # ffmpeg: brew install ffmpeg

Запуск:
  python3 seamless_transcribe_mac.py запись.m4a
  python3 seamless_transcribe_mac.py запись.m4a --seg 30 --max-seconds 120   # тест на 2 мин
"""
import os
# ВАЖНО: выставить ДО импорта torch
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")  # снять лимит памяти MPS

import argparse
import io
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import torchaudio
from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

MODEL_ID = "facebook/seamless-m4t-v2-large"
SR = 16000

# ffmpeg: PATH или homebrew
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"

# схлопывание подряд идущих повторов слова/фразы (1–5 слов):
# "rahbari rahbari" -> "rahbari", "bo'lim rahbari bo'lim rahbari" -> "bo'lim rahbari"
_REPEAT = re.compile(r"\b([\w'’ʻʼ]+(?:\s+[\w'’ʻʼ]+){0,4})(?:\s+\1\b)+", re.IGNORECASE)


def collapse_repeats(text: str) -> str:
    prev = None
    while prev != text:
        prev = text
        text = _REPEAT.sub(r"\1", text)
    return text.strip()


def load_audio_16k_mono(path: str, max_seconds=None) -> torch.Tensor:
    cmd = [FFMPEG, "-y", "-i", path, "-ar", str(SR), "-ac", "1", "-f", "wav", "pipe:1"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    wav, sr = torchaudio.load(io.BytesIO(raw))
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    wav = wav.mean(dim=0)
    if max_seconds:
        wav = wav[: int(max_seconds * SR)]
    return wav


def pick_device(choice: str) -> str:
    if choice == "cpu":
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    print("⚠️  MPS недоступен — работаю на CPU (медленнее)")
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--seg", type=float, default=30.0, help="длина сегмента, сек (по умолчанию 30)")
    ap.add_argument("--max-seconds", type=float, default=None, help="ограничить длину (для теста)")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--fp32", action="store_true", help="float32 вместо float16 (надёжнее, но больше памяти)")
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()

    if not Path(args.input).exists():
        print(f"❌ файл не найден: {args.input}"); sys.exit(1)

    device = pick_device(args.device)
    # на MPS float16 быстрее и легче; --fp32 для максимальной совместимости
    dtype = torch.float32 if (args.fp32 or device == "cpu") else torch.float16

    print(f"⏳ Загружаю {MODEL_ID} (device={device}, dtype={str(dtype).split('.')[-1]})...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device).eval()

    wav = load_audio_16k_mono(args.input, args.max_seconds)
    total_sec = len(wav) / SR
    seg_len = int(args.seg * SR)
    n_seg = (len(wav) + seg_len - 1) // seg_len
    print(f"🎧 {total_sec:.1f} сек → {n_seg} сегментов по {args.seg:.0f} сек")

    out_path = args.output or (str(Path(args.input).with_suffix("")) + ".seamless.txt")
    Path(out_path).write_text("", encoding="utf-8")
    texts = []
    for i in range(n_seg):
        seg = wav[i * seg_len : (i + 1) * seg_len]
        inputs = processor(audio=seg, sampling_rate=SR, return_tensors="pt")
        inputs = {k: (v.to(device, dtype) if v.is_floating_point() else v.to(device))
                  for k, v in inputs.items()}
        with torch.inference_mode():
            # no_repeat_ngram_size + repetition_penalty убирают зацикливания
            # ("A.A.A", "iltimos iltimos", "#ah #ah"), которые ловит Seamless
            tokens = model.generate(
                **inputs, tgt_lang="uzn",
                no_repeat_ngram_size=3, repetition_penalty=1.1,
            )
        text = collapse_repeats(processor.decode(tokens[0].tolist(), skip_special_tokens=True))
        texts.append(text)
        # пишем по ходу — если прервётся, прогресс сохранится
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"  [{i+1}/{n_seg}] {text}")

    print(f"\n✅ Готово: {out_path}")


if __name__ == "__main__":
    main()
