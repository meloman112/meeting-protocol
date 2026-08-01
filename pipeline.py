#!/usr/bin/env python3
"""
Двухэтапный пайплайн: транскрипция → протокол (укреплённый под шумный транскрипт).

MAP:      чанк → LLM → JSON с фактами (на узбекском)
REDUCE-1: канонизация участников (слияние искажённых имён) — 1 LLM-вызов
REDUCE-2: детерминированный мёрж/дедуп фактов
GEN:      сжатые факты → LLM → официальный протокол (узбекский)

Бэкенд: OpenAI-совместимый API (MLX-сервер или Ollama /v1).
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from src.llm import make_client
from src.cleaner import clean
from src.chunker import split_into_chunks
from src.extractor import extract_facts_from_chunk
from src.canonicalize import canonicalize_participants
from src.merger import merge_facts
from src.protocol_gen import generate_protocol
from src.pdf_writer import save_pdf

# MLX-сервер (mlx_lm.server), OpenAI-совместимый эндпоинт
MLX_BASE_URL = "http://localhost:8080/v1"
DEFAULT_MODEL = "mlx-community/gemma-4-e4b-it-OptiQ-4bit"
DEFAULT_CHUNK_SIZE = 3000
DEFAULT_OVERLAP = 200
EXTRACT_MAX_TOKENS = 1536
PROTOCOL_MAX_TOKENS = 4096


def run_pipeline(
    input_path: Path,
    output_base: str,
    *,
    model: str,
    base_url: str,
    chunk_size: int,
    overlap: int,
    meeting_date: str,
    place: str,
    chair: str,
    topic: str,
    save_facts: bool,
    verbose: bool,
) -> None:
    client = make_client(base_url)

    # ── Загрузка и очистка ──────────────────────────────────────────────────
    print(f"\n[1/6] Загрузка транскрипции: {input_path}")
    raw = input_path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Файл транскрипции пуст: {input_path}")
    print(f"      Сырой текст: {len(raw):,} символов")

    clean_text = clean(raw)
    print(f"      После очистки: {len(clean_text):,} символов")

    # ── Нарезка ─────────────────────────────────────────────────────────────
    print(f"\n[2/6] Нарезка на чанки (размер={chunk_size}, перекрытие={overlap})")
    chunks = split_into_chunks(clean_text, chunk_size=chunk_size, overlap=overlap)
    print(f"      Чанков: {len(chunks)}")

    # ── MAP: Экстракция ─────────────────────────────────────────────────────
    print(f"\n[3/6] MAP — извлечение фактов ({model})")
    all_facts = []
    for i, chunk in enumerate(chunks, 1):
        print(f"  Чанк {i}/{len(chunks)} ({len(chunk)} симв.)...", end=" ", flush=True)
        facts = extract_facts_from_chunk(
            client, chunk, model=model, max_tokens=EXTRACT_MAX_TOKENS, verbose=verbose,
        )
        totals = sum(len(v) for v in facts.values() if isinstance(v, list))
        print(f"извлечено {totals} фактов")
        all_facts.append(facts)

    # ── REDUCE-2: Мёрж/дедуп ────────────────────────────────────────────────
    print(f"\n[4/6] Объединение и дедупликация фактов")
    merged = merge_facts(all_facts)
    counts = {k: len(v) for k, v in merged.items() if isinstance(v, list)}
    for k, n in counts.items():
        print(f"      {k}: {n}")

    # ── REDUCE-1: Канонизация участников ────────────────────────────────────
    print(f"\n[5/6] Канонизация участников (слияние искажённых имён)")
    before = len(merged.get("участники", []))
    merged["участники"] = canonicalize_participants(
        client, merged.get("участники", []), model=model, verbose=verbose,
    )
    print(f"      участники: {before} → {len(merged['участники'])}")

    if save_facts:
        facts_path = Path(f"{output_base}_facts.json")
        facts_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"      Факты сохранены: {facts_path}")

    # ── GEN: Генерация протокола ────────────────────────────────────────────
    print(f"\n[6/6] Генерация протокола ({model})")
    protocol = generate_protocol(
        client, merged, model=model, max_tokens=PROTOCOL_MAX_TOKENS,
        meeting_date=meeting_date, place=place, chair=chair, topic=topic,
    )

    # ── Сохранение ──────────────────────────────────────────────────────────
    txt_path = Path(f"{output_base}.txt")
    pdf_path = Path(f"{output_base}.pdf")
    txt_path.write_text(protocol, encoding="utf-8")
    save_pdf(protocol, pdf_path)

    print(f"\n✅ Протокол готов:")
    print(f"   TXT: {txt_path.resolve()}")
    print(f"   PDF: {pdf_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Пайплайн: транскрипция → протокол (MLX/Ollama, укреплён под шум)"
    )
    parser.add_argument("-i", "--input", default="result.txt",
                        help="Файл транскрипции")
    parser.add_argument("-o", "--output", default="protocol",
                        help="Базовое имя выходных файлов")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Имя модели (по умолчанию: {DEFAULT_MODEL})")
    parser.add_argument("--base-url", default=MLX_BASE_URL,
                        help=f"URL OpenAI-совместимого API (по умолчанию: {MLX_BASE_URL})")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                        help=f"Размер чанка в символах (по умолчанию: {DEFAULT_CHUNK_SIZE})")
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP,
                        help=f"Перекрытие чанков (по умолчанию: {DEFAULT_OVERLAP})")
    parser.add_argument("--date", default="", help="Дата совещания (по умолчанию: сегодня)")
    parser.add_argument("--place", default="ko‘rsatilmagan", help="Место проведения")
    parser.add_argument("--chair", default="ko‘rsatilmagan", help="Председатель")
    parser.add_argument("--topic", default="ko‘rsatilmagan", help="Тема совещания")
    parser.add_argument("--save-facts", action="store_true",
                        help="Сохранить извлечённые факты в JSON")
    parser.add_argument("--verbose", action="store_true", help="Подробный вывод")

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Файл не найден: {input_path}", file=sys.stderr)
        sys.exit(1)

    meeting_date = args.date or date.today().strftime("%d.%m.%Y")

    try:
        run_pipeline(
            input_path, args.output,
            model=args.model, base_url=args.base_url,
            chunk_size=args.chunk_size, overlap=args.overlap,
            meeting_date=meeting_date, place=args.place, chair=args.chair, topic=args.topic,
            save_facts=args.save_facts, verbose=args.verbose,
        )
    except KeyboardInterrupt:
        print("\n⚠️  Прервано пользователем", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Ошибка: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
