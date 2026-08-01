#!/usr/bin/env python3
"""
Транскрипция → Ollama → официальный протокол (TXT + PDF).
Весь текст отправляется одним запросом. Механическая очистка через src.cleaner.
"""

import argparse
import os
import sys
from datetime import date
from pathlib import Path

from fpdf import FPDF
from ollama import Client

OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "gemma4:e4b-mlx"
DEFAULT_NUM_CTX = 65536

SYSTEM_PROMPT = """Ты — стенограф-оформитель. Твоя единственная задача — взять стенограмму совещания и оформить её как официальный протокол, НЕ теряя ни одного факта.

ЗАПРЕЩЕНО:
- Сокращать, обобщать или перефразировать решения и поручения
- Выбрасывать цифры, даты, имена, названия систем или объектов
- Добавлять что-либо от себя
- Использовать markdown (*, #, **, и т.д.)

ОБЯЗАТЕЛЬНО:
- Цитировать решения и поручения близко к тексту стенограммы
- Включить ВСЕ упомянутые имена участников
- Включить ВСЕ цифры, проценты, суммы, сроки — дословно
- Включить ВСЕ конкретные задачи с указанием ответственного
- Перечислить ВСЕ темы, которые реально обсуждались
- Писать только на русском языке, официальным деловым стилем"""

USER_PROMPT_TEMPLATE = """Оформи официальный протокол строго по шаблону ниже.

Метаданные совещания:
- Дата: {date}
- Место проведения: {place}
- Председательствовал: {chair}
- Тема совещания: {topic}

СТЕНОГРАММА:
{transcription}

Заполни шаблон. Каждый раздел — на основе стенограммы выше. Не сокращай.

═══════════════════════════════════════════════════
                    ПРОТОКОЛ
             совещания по теме: {topic}
═══════════════════════════════════════════════════

Дата и место проведения:
Председательствовал:
Присутствовали:

ПОВЕСТКА ДНЯ:
[перечисли все темы, которые реально обсуждались в стенограмме, по порядку]
1.

ХОД ОБСУЖДЕНИЯ:
[по каждому пункту повестки: кто что говорил, какие позиции высказывались, какие цифры и факты назывались — подробно, не сокращая]

ПРИНЯТЫЕ РЕШЕНИЯ:
[все решения из стенограммы — дословно или максимально близко к тексту]
1.

ПОРУЧЕНИЯ:
[все конкретные задачи с ответственным и сроком. Если срок не назван — писать «срок не указан»]
1. [Ответственный] — [задача] — Срок: [срок]

КЛЮЧЕВЫЕ ЦИФРЫ И ФАКТЫ:
[все конкретные числа, проценты, суммы, объёмы, названия систем/объектов из стенограммы]

ПРОЧИЕ ВОПРОСЫ:
[темы, упомянутые вскользь, вопросы без решения, открытые пункты]

Следующее совещание:
Протокол составил: _______________
"""


def load_transcription(path: Path) -> str:
    from src.cleaner import clean
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Файл транскрипции пуст: {path}")
    cleaned = clean(raw)
    print(f"Очистка: {len(raw):,} → {len(cleaned):,} символов")
    return cleaned


def get_client(host: str) -> Client:
    return Client(host=host)


def generate_protocol(
    client: Client,
    transcription: str,
    *,
    model: str,
    num_ctx: int,
    meeting_date: str,
    place: str,
    chair: str,
    topic: str,
) -> str:
    user_prompt = USER_PROMPT_TEMPLATE.format(
        date=meeting_date,
        place=place,
        chair=chair,
        topic=topic,
        transcription=transcription,
    )

    print(f"Отправляю {len(transcription):,} символов в Ollama ({model}, ctx={num_ctx})...")

    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        options={
            "num_ctx": num_ctx,
            "temperature": 0.3,
            "num_predict": 8192,
        },
    )

    protocol = response.message.content
    if not protocol:
        raise RuntimeError("Ollama вернул пустой ответ")

    if response.prompt_eval_count is not None:
        print(
            f"Токены: prompt={response.prompt_eval_count}, "
            f"completion={response.eval_count}, "
            f"total={response.prompt_eval_count + (response.eval_count or 0)}"
        )

    return protocol.strip()


class ProtocolPDF(FPDF):
    def __init__(self):
        super().__init__()
        font_path = self._find_cyrillic_font()
        self.add_font("DejaVu", "", font_path)
        self.add_font("DejaVu", "B", font_path)
        self.set_auto_page_break(auto=True, margin=20)

    @staticmethod
    def _find_cyrillic_font() -> str:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        raise FileNotFoundError(
            "Не найден шрифт DejaVuSans для кириллицы. "
            "Установи: sudo apt install fonts-dejavu"
        )

    def write_protocol(self, text: str):
        self.add_page()
        self.set_font("DejaVu", "", 11)
        for line in text.splitlines():
            self.multi_cell(0, 7, line)
            self.ln(1)


def save_pdf(protocol: str, path: Path):
    pdf = ProtocolPDF()
    pdf.write_protocol(protocol)
    pdf.output(str(path))


def main():
    parser = argparse.ArgumentParser(description="Генерация протокола через Ollama")
    parser.add_argument(
        "-i", "--input",
        default="result.txt",
        help="Файл транскрипции (по умолчанию: result.txt)",
    )
    parser.add_argument(
        "-o", "--output",
        default="protocol",
        help="Базовое имя выходных файлов без расширения (по умолчанию: protocol)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Модель Ollama (по умолчанию: gemma3:4b)")
    parser.add_argument("--base-url", default=OLLAMA_BASE_URL, help="URL Ollama API")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX, help="Размер контекста Ollama")
    parser.add_argument("--date", default="", help="Дата совещания")
    parser.add_argument("--place", default="не указано", help="Место проведения")
    parser.add_argument("--chair", default="не указано", help="Председатель")
    parser.add_argument("--topic", default="не указано", help="Тема совещания")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Файл не найден: {input_path}", file=sys.stderr)
        sys.exit(1)

    meeting_date = args.date or date.today().strftime("%d.%m.%Y")

    try:
        transcription = load_transcription(input_path)
        client = get_client(args.base_url)
        protocol = generate_protocol(
            client,
            transcription,
            model=args.model,
            num_ctx=args.num_ctx,
            meeting_date=meeting_date,
            place=args.place,
            chair=args.chair,
            topic=args.topic,
        )

        txt_path = Path(f"{args.output}.txt")
        pdf_path = Path(f"{args.output}.pdf")

        txt_path.write_text(protocol, encoding="utf-8")
        save_pdf(protocol, pdf_path)

        print(f"\n✅ Протокол сохранён:")
        print(f"   TXT: {txt_path.resolve()}")
        print(f"   PDF: {pdf_path.resolve()}")

    except Exception as e:
        print(f"❌ Ошибка: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
