import os
import sys
import shutil
import subprocess

# --- Linux / Ubuntu пути (вместо homebrew на маке) ---
FFMPEG_BIN = "/usr/bin/ffmpeg"
FFPROBE_BIN = "/usr/bin/ffprobe"
# whisper-cli из CUDA-сборки whisper.cpp (см. setup_whisper_cuda.sh)
WHISPER_BIN = os.path.expanduser("~/whisper.cpp/build/bin/whisper-cli")

# По результатам теста Aisha явно точнее large-v3-turbo на этой записи —
# оставляем её как основную модель.
MODEL_PATH = os.path.expanduser("~/.ggml-models/ggml-medium-uz-aisha.bin")

VAD_MODEL_PATH = os.path.expanduser("~/.ggml-models/ggml-silero-v6.2.0.bin")
# В тесте вариант без VAD оказался чуть чище — выключаем по умолчанию.
USE_VAD = False
VAD_THRESHOLD = 0.30

NO_SPEECH_THOLD = 0.8

# --- Производительность на этой машине (i5-9300H 8 потоков + GTX 1050 CUDA) ---
N_THREADS = os.cpu_count() or 8   # потоки CPU для энкодера/декодера
USE_GPU = True                    # whisper.cpp с CUDA по умолчанию использует GPU
USE_FLASH_ATTN = True             # ускоряет и экономит VRAM на CUDA, без потери качества

CHUNK_MINUTES = 10           # размер исходной нарезки
WORKDIR = os.path.expanduser("~/.whisper_chunks_tmp")

# Если кусок выдал меньше символов на минуту звука, чем это число —
# считаем результат подозрительным и пересчитываем кусок по половинкам.
MIN_CHARS_PER_MIN = 150
MAX_SPLIT_DEPTH = 3          # глубже не делим (иначе куски становятся совсем крошечными)
MIN_SPLITTABLE_SEC = 40      # кусок короче этого не делим — дальше уже бессмысленно

USE_PREPROCESSING = True           # включить/выключить предварительную обработку (VAD + шумоподавление)


def get_duration_seconds(path):
    result = subprocess.run(
        [FFPROBE_BIN, "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def split_into_chunks(input_file, workdir):
    print(f"⏳ Конвертируем и режем {input_file} на части по {CHUNK_MINUTES} мин...")
    if os.path.exists(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir)

    pattern = os.path.join(workdir, "chunk_%04d.wav")
    command = [
        FFMPEG_BIN, "-y", "-i", input_file]
    if USE_PREPROCESSING:
        # highpass убирает низкочастотный гул (кондиционер, вибрация стола);
        # loudnorm выравнивает громкость, поднимая тихие голоса
        command += ["-af", "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11"]

    command += ["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        "-f", "segment",
        "-segment_time", str(CHUNK_MINUTES * 60),
        "-reset_timestamps", "1",
        pattern,
        ]

    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode != 0:
        print("❌ Ошибка при конвертации/нарезке через ffmpeg!")
        sys.exit(1)

    chunks = sorted(
        os.path.join(workdir, f) for f in os.listdir(workdir) if f.endswith(".wav")
    )
    print(f"✅ Готово: {len(chunks)} частей.")
    return chunks


def run_whisper(wav_file, lang):
    command = [
        WHISPER_BIN, "-m", MODEL_PATH, "-f", wav_file, "-l", lang,
        "-nt", "-mc", "0", "-bs", "5",
        "-et", "2.4", "-lpt", "-1.0", "-nth", str(NO_SPEECH_THOLD),
        "-t", str(N_THREADS),
    ]
    if USE_FLASH_ATTN:
        command += ["-fa"]
    if not USE_GPU:
        command += ["-ng"]   # --no-gpu
    if USE_VAD:
        command += ["--vad", "--vad-model", VAD_MODEL_PATH,
                     "--vad-threshold", str(VAD_THRESHOLD)]

    process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, errors="replace")
    if process.returncode != 0:
        return None
    # выкидываем пустые строки, оставляем только распознанный текст
    lines = [l.strip() for l in process.stdout.splitlines() if l.strip()]
    return "\n".join(lines).strip()


def split_wav_in_half(wav_path, out_a, out_b, half_sec):
    subprocess.run([FFMPEG_BIN, "-y", "-i", wav_path, "-t", str(half_sec), "-c", "copy", out_a],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([FFMPEG_BIN, "-y", "-i", wav_path, "-ss", str(half_sec), "-c", "copy", out_b],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def transcribe_with_retry(wav_path, lang, depth=0, label=""):
    duration = get_duration_seconds(wav_path)
    minutes = duration / 60.0
    text = run_whisper(wav_path, lang)

    expected_min_chars = MIN_CHARS_PER_MIN * minutes
    too_short = (text is None) or (minutes > 0.4 and len(text or "") < expected_min_chars)

    if too_short and depth < MAX_SPLIT_DEPTH and duration > MIN_SPLITTABLE_SEC:
        got = len(text) if text else 0
        print(f"   ⚠️  {label}: {got} симв. на {minutes:.1f} мин — подозрительно мало, делим пополам...")
        half = duration / 2
        out_a = wav_path + f".a{depth}.wav"
        out_b = wav_path + f".b{depth}.wav"
        split_wav_in_half(wav_path, out_a, out_b, half)

        text_a = transcribe_with_retry(out_a, lang, depth + 1, label + ".a")
        text_b = transcribe_with_retry(out_b, lang, depth + 1, label + ".b")

        os.remove(out_a)
        os.remove(out_b)
        return ((text_a or "") + "\n" + (text_b or "")).strip()

    return text or ""


def main():
    if len(sys.argv) < 2:
        print("Использование: python3 transcribe_v4_linux.py <путь_к_файлу> [язык]")
        sys.exit(1)

    input_file = sys.argv[1]
    lang = sys.argv[2] if len(sys.argv) > 2 else "uz"

    if not os.path.exists(input_file):
        print(f"❌ Файл не найден: {input_file}")
        sys.exit(1)
    if not os.path.exists(WHISPER_BIN):
        print(f"❌ whisper-cli не найден: {WHISPER_BIN}\n   Сначала собери whisper.cpp: bash setup_whisper_cuda.sh")
        sys.exit(1)
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Модель не найдена: {MODEL_PATH}")
        sys.exit(1)

    file_name_without_ext, _ = os.path.splitext(input_file)
    output_txt_file = file_name_without_ext + ".txt"
    open(output_txt_file, "w", encoding="utf-8").close()

    chunks = split_into_chunks(input_file, WORKDIR)
    total = len(chunks)

    for i, chunk in enumerate(chunks, start=1):
        start_min = (i - 1) * CHUNK_MINUTES
        print(f"\n🤖 Часть {i}/{total} (~{start_min}–{start_min + CHUNK_MINUTES} мин записи)...")
        text = transcribe_with_retry(chunk, lang, label=f"часть {i}")

        with open(output_txt_file, "a", encoding="utf-8") as f:
            if text:
                f.write(text + "\n\n")
                print(text)
                print(f"✅ Часть {i}: {len(text)} символов (после всех пересчётов)")
            else:
                f.write(f"[Часть {i} (~{start_min}-{start_min + CHUNK_MINUTES} мин): "
                        f"речь не найдена даже после дробления — проверьте вручную]\n\n")
                print(f"⚠️  Часть {i}: пусто даже после дробления — нужна ручная проверка")

        os.remove(chunk)

    shutil.rmtree(WORKDIR, ignore_errors=True)
    print(f"\n🎉 Готово! Транскрипция сохранена в:\n👉 {output_txt_file}\n")


if __name__ == "__main__":
    main()
