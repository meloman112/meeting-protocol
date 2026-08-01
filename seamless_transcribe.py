#!/usr/bin/env python3
"""
Транскрипция через facebook/seamless-m4t-v2-large (узбекский = "uzn").

Грузит ТОЛЬКО речь→текст часть (SeamlessM4Tv2ForSpeechToText, без вокодера),
fp16 на CUDA с откатом на CPU при нехватке памяти.
Аудио режется на короткие сегменты (Seamless плохо работает с длинными).

Использование:
  python3 seamless_transcribe.py <аудио> [--max-seconds N] [--seg 20] [--device auto|cuda|cpu]
"""
import argparse
import subprocess
import sys
from pathlib import Path

import torch
import torchaudio
from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

MODEL_ID = "facebook/seamless-m4t-v2-large"
SR = 16000


def load_audio_16k_mono(path: str, max_seconds: float | None) -> torch.Tensor:
    # ffmpeg сразу даёт 16k mono PCM s16le — читаем raw, без torchaudio/torchcodec
    cmd = ["ffmpeg", "-y", "-i", path, "-ar", str(SR), "-ac", "1",
           "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    import numpy as np
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    wav = torch.from_numpy(audio.copy())  # уже 16k mono
    if max_seconds:
        wav = wav[: int(max_seconds * SR)]
    return wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--max-seconds", type=float, default=None, help="ограничить длину (для теста)")
    ap.add_argument("--seg", type=float, default=20.0, help="длина сегмента, сек")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()

    if not Path(args.input).exists():
        print(f"❌ файл не найден: {args.input}"); sys.exit(1)

    want_cuda = args.device in ("auto", "cuda") and torch.cuda.is_available()
    dtype = torch.float16 if want_cuda else torch.float32

    print(f"⏳ Загружаю {MODEL_ID} ({'cuda fp16' if want_cuda else 'cpu fp32'})...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained(MODEL_ID, torch_dtype=dtype)
    device = "cpu"
    if want_cuda:
        try:
            model = model.to("cuda")
            device = "cuda"
            print(f"✅ на GPU, VRAM занято: {torch.cuda.memory_allocated()/1e9:.2f} ГБ")
        except torch.cuda.OutOfMemoryError:
            print("⚠️  не влезло в VRAM — откат на CPU")
            torch.cuda.empty_cache()
            model = model.to("cpu").float()
            device = "cpu"
    model.eval()

    wav = load_audio_16k_mono(args.input, args.max_seconds)
    total_sec = len(wav) / SR
    seg_len = int(args.seg * SR)
    n_seg = (len(wav) + seg_len - 1) // seg_len
    print(f"🎧 {total_sec:.1f} сек → {n_seg} сегментов по {args.seg} сек")

    out_path = args.output or (str(Path(args.input).with_suffix("")) + ".seamless.txt")
    def transcribe_seg(seg, dev):
        inputs = processor(audio=seg, sampling_rate=SR, return_tensors="pt").to(dev)
        if dev == "cuda":
            inputs = {k: (v.half() if v.is_floating_point() else v) for k, v in inputs.items()}
        with torch.inference_mode():
            # no_repeat_ngram_size + repetition_penalty убирают зацикливания Seamless
            tokens = model.generate(
                **inputs, tgt_lang="uzn",
                no_repeat_ngram_size=3, repetition_penalty=1.1,
            )
        return processor.decode(tokens[0].tolist(), skip_special_tokens=True).strip()

    texts = []
    for i in range(n_seg):
        seg = wav[i * seg_len : (i + 1) * seg_len]
        try:
            text = transcribe_seg(seg, device)
        except torch.cuda.OutOfMemoryError:
            print("  ⚠️  OOM на GPU — перевожу модель на CPU и продолжаю там...")
            torch.cuda.empty_cache()
            model = model.to("cpu").float()
            device = "cpu"
            text = transcribe_seg(seg, device)
        texts.append(text)
        print(f"  [{i+1}/{n_seg}] {text}")

    Path(out_path).write_text("\n".join(texts), encoding="utf-8")
    print(f"\n✅ Готово: {out_path}")


if __name__ == "__main__":
    main()
