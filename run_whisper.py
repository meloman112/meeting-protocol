import os
from faster_whisper import WhisperModel

# Задаем размер модели и устройство (видеокарта)
model_size = "small"
# float16 идеально подходит для видеокарт Nvidia, экономя память
model = WhisperModel(model_size, device="cuda", compute_type="int8")

# Укажи имя своего аудиофайла в этой же папке
audio_file = "/home/meloman/Downloads/audio1025337633.m4a" 

if not os.path.exists(audio_file):
    print(f"❌ Файл {audio_file} не найден! Положи аудио в папку со скриптом.")
else:
    print(f"🚀 Начинаю расшифровку файла {audio_file} через модель {model_size}...")
    
    # beam_size=5 делает распознавание точнее
    segments, info = model.transcribe(audio_file, beam_size=5, language="ru")

    print(f"Detected language '{info.language}' with probability {info.language_probability:.2f}")

    # Сохраняем результат в текстовый файл
    with open("result.txt", "w", encoding="utf-8") as f:
        for segment in segments:
            text_line = f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}\n"
            print(text_line, end="") # Выводим в консоль
            f.write(text_line)       # Записываем в файл

    print("\n✅ Расшифровка завершена! Результат сохранен в result.txt")