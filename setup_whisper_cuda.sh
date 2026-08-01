#!/usr/bin/env bash
# Сборка whisper.cpp с CUDA под GTX 1050 (Pascal, sm_61) на Ubuntu 24.04.
# Запуск:  bash setup_whisper_cuda.sh
set -euo pipefail

WHISPER_DIR="$HOME/whisper.cpp"
CUDA_ARCH=61   # GTX 1050 = compute capability 6.1

echo "==> [1/5] Проверка свободного места на диске"
AVAIL_GB=$(df --output=avail -BG "$HOME" | tail -1 | tr -dc '0-9')
echo "    Свободно: ${AVAIL_GB} GB"
if [ "${AVAIL_GB}" -lt 8 ]; then
  echo "❌ Нужно минимум ~8 GB свободного места (CUDA toolkit ~4-5GB + сборка)."
  echo "   Освободи диск и запусти скрипт снова."
  exit 1
fi

echo "==> [2/5] Установка зависимостей (нужен sudo)"
sudo apt-get update
# cmake + компиляторы + CUDA toolkit (nvcc, cuBLAS).
# gcc-12/g++-12: CUDA 12.0 не поддерживает gcc-13 (дефолт 24.04) как host-компилятор.
sudo apt-get install -y --no-install-recommends \
  git cmake build-essential gcc-12 g++-12 nvidia-cuda-toolkit

echo "==> [3/5] Клонирование whisper.cpp"
if [ -d "$WHISPER_DIR/.git" ]; then
  echo "    Уже склонировано, обновляю..."
  git -C "$WHISPER_DIR" pull --ff-only
else
  git clone https://github.com/ggml-org/whisper.cpp "$WHISPER_DIR"
fi

echo "==> [4/5] Сборка с CUDA (arch sm_${CUDA_ARCH}, host-компилятор g++-12)"
cd "$WHISPER_DIR"
cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DCMAKE_CUDA_HOST_COMPILER=g++-12 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)" --config Release

echo "==> [5/5] Проверка"
BIN="$WHISPER_DIR/build/bin/whisper-cli"
if [ -x "$BIN" ]; then
  echo "✅ Собрано: $BIN"
  "$BIN" --help >/dev/null 2>&1 && echo "✅ whisper-cli запускается."
  echo
  echo "Дальше:"
  echo "  1) Скопируй модель с мака в:  ~/.ggml-models/ggml-medium-uz-aisha.bin"
  echo "  2) Запусти:  python3 transcribe_v4_linux.py <аудио> uz"
else
  echo "❌ Бинарник не появился — смотри ошибки сборки выше."
  exit 1
fi
