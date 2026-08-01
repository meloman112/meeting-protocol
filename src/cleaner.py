"""
Очистка сырой транскрипции Whisper:
- убирает таймкоды [0.00s -> 2.00s]
- убирает строки-субтитры (редактор/корректор)
- расклеивает слипшиеся предложения (...rahbarim.Uzatuvga -> ...rahbarim. Uzatuvga)
- убирает подряд идущие повторы (артефакт Whisper)
- нормализует пробелы и пунктуацию
"""
import re

_JUNK_PATTERNS = [
    re.compile(r"Редактор субтитров\s+[А-ЯA-Z][а-яa-z]*\."),
    re.compile(r"Корректор\s+[А-ЯA-Z][а-яa-z]*\."),
    re.compile(r"^Субтитры\b", re.I),
]
_TIMESTAMP = re.compile(r"\[\d+\.\d+s\s*->\s*\d+\.\d+s\]\s*")
_MULTI_SPACE = re.compile(r" {2,}")
_MULTI_NEWLINE = re.compile(r"\n{3,}")

# Знак конца предложения, сразу за которым идёт буква (без пробела) — типичный
# артефакт этого транскрипта: "rahbarim.Uzatuvga". Перед цифрой НЕ трогаем (даты/числа).
_GLUED = re.compile(r"([.!?])(?=[A-Za-zА-Яа-яЎўҚқҒғҲҳʼʻ'‘’“”])")
# Повтор одной и той же фразы 2+ раз подряд (Whisper зацикливается).
_REPEAT = re.compile(r"(\b[\wʼʻ'‘’\- ]{4,40}?\b)(?:[ ,]+\1){1,}", re.IGNORECASE)


def clean(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        line = _TIMESTAMP.sub("", line).strip()
        if not line:
            continue
        if any(p.search(line) for p in _JUNK_PATTERNS):
            continue
        lines.append(line)

    text = "\n".join(lines)
    text = _GLUED.sub(r"\1 ", text)          # расклеиваем предложения
    text = _REPEAT.sub(r"\1", text)          # схлопываем повторы
    text = _MULTI_SPACE.sub(" ", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()
