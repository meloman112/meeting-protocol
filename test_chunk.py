import os
import sys
import subprocess

FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg"
WHISPER_BIN = "/opt/homebrew/bin/whisper-cli"

# Поправьте пути под себя, если отличаются
MODEL_AISHA = os.path.expanduser("~/.ggml-models/ggml-medium-uz-aisha.bin")
MODEL_LARGE = os.path.expanduser("~/.ggml-models/ggml-large-v3-turbo.bin")
VAD_MODEL_PATH = os.path.expanduser("~/.ggml-models/ggml-silero-v6.2.0.bin")

WORKDIR = os.path.expanduser("~/.whisper_diag_tmp")


def extract_snippet(input_file, start_sec, duration_sec, out_path, preprocess):
    """Вырезает кусок и конвертирует в WAV 16kHz mono, опционально с очисткой звука."""
    command = [FFMPEG_BIN, "-y", "-ss", str(start_sec), "-t", str(duration_sec),
               "-i", input_file]
    if preprocess:
        # highpass убирает низкочастотный гул (кондиционер, вибрация стола);
        # loudnorm выравнивает громкость, поднимая тихие голоса
        command += ["-af", "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11"]
    command += ["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", out_path]

    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode != 0:
        print(f"❌ Ошибка ffmpeg при вырезании кусочка в {out_path}")
        sys.exit(1)


def run_whisper(wav_path, model_path, use_vad, lang="uz"):
    command = [
        WHISPER_BIN, "-m", model_path, "-f", wav_path, "-l", lang,
        "-nt", "-mc", "0", "-bs", "5", "-nth", "0.8",
    ]
    if use_vad:
        command += ["--vad", "--vad-model", VAD_MODEL_PATH,
                     "--vad-threshold", "0.3"]

    process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, errors="replace")
    return process.stdout.strip()


def main():
    if len(sys.argv) < 4:
        print("Использование: python3 test_chunk.py <файл> <старт_сек> <длительность_сек>")
        print("Пример: python3 test_chunk.py /Users/dastan/Downloads/audio.m4a 5400 90")
        sys.exit(1)

    input_file = sys.argv[1]
    start_sec = float(sys.argv[2])
    duration_sec = float(sys.argv[3])

    os.makedirs(WORKDIR, exist_ok=True)

    configs = [
        ("Aisha medium, VAD ВКЛ, без обработки звука", MODEL_AISHA, True, False),
        ("Aisha medium, VAD ВЫКЛ, без обработки звука", MODEL_AISHA, False, False),
        ("Aisha medium, VAD ВЫКЛ, + очистка звука", MODEL_AISHA, False, True),
        ("Large-v3-turbo, VAD ВЫКЛ, без обработки звука", MODEL_LARGE, False, False),
        ("Large-v3-turbo, VAD ВЫКЛ, + очистка звука", MODEL_LARGE, False, True),
    ]

    for i, (label, model_path, use_vad, preprocess) in enumerate(configs):
        if not os.path.exists(model_path):
            print(f"\n=== {label} ===\n⚠️ модель не найдена: {model_path}, пропускаем")
            continue

        wav_path = os.path.join(WORKDIR, f"snippet_{i}.wav")
        extract_snippet(input_file, start_sec, duration_sec, wav_path, preprocess)
        text = run_whisper(wav_path, model_path, use_vad)

        print(f"\n=== {label} ===")
        print(text if text else "(пусто — ничего не распознано)")

    print(f"\n🎧 WAV-файлы для прослушивания (проверить, что звук реально содержит речь):\n{WORKDIR}/")


if __name__ == "__main__":
    main()