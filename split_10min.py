import os
import sys
import subprocess

FFMPEG_BIN = "/usr/bin/ffmpeg"

CHUNK_MINUTES = 10   # размер куска в минутах


def main():
    if len(sys.argv) < 2:
        print("Использование: python3 split_10min.py <файл> [папка_вывода] [минут]")
        print("Пример:        python3 split_10min.py запись.m4a")
        sys.exit(1)

    input_file = sys.argv[1]
    if not os.path.exists(input_file):
        print(f"❌ Файл не найден: {input_file}")
        sys.exit(1)

    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(input_file)[0] + "_chunks"
    minutes = int(sys.argv[3]) if len(sys.argv) > 3 else CHUNK_MINUTES

    os.makedirs(out_dir, exist_ok=True)
    ext = os.path.splitext(input_file)[1] or ".m4a"
    pattern = os.path.join(out_dir, f"chunk_%04d{ext}")

    print(f"⏳ Режем {input_file} на куски по {minutes} мин → {out_dir}/")
    # -c copy = без перекодирования (быстро, без потери качества).
    # -reset_timestamps 1 = каждый кусок начинается с 0.
    command = [
        FFMPEG_BIN, "-y", "-i", input_file,
        "-c", "copy",
        "-f", "segment",
        "-segment_time", str(minutes * 60),
        "-reset_timestamps", "1",
        pattern,
    ]

    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        print("❌ Ошибка ffmpeg:\n" + result.stderr.strip()[-800:])
        sys.exit(1)

    chunks = sorted(f for f in os.listdir(out_dir) if f.startswith("chunk_"))
    print(f"✅ Готово: {len(chunks)} кусков в {out_dir}/")
    for c in chunks:
        print("   •", c)


if __name__ == "__main__":
    main()
