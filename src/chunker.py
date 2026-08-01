"""
Нарезка очищенного текста на чанки для маленьких моделей.

Целевой размер: ~2000 символов (≈ 700-1000 токенов для русского).
Перекрытие: 200 символов — чтобы не терять смысл на границах.
Разбиваем по предложениям, не режем на середине.
"""
from __future__ import annotations


def split_into_chunks(text: str, chunk_size: int = 2000, overlap: int = 200) -> list[str]:
    sentences = _split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent) + 1  # +1 для пробела
        if current_len + sent_len > chunk_size and current:
            chunk_text = " ".join(current).strip()
            chunks.append(chunk_text)
            # перекрытие: берём последние предложения суммарно <= overlap
            tail: list[str] = []
            tail_len = 0
            for s in reversed(current):
                if tail_len + len(s) + 1 > overlap:
                    break
                tail.insert(0, s)
                tail_len += len(s) + 1
            current = tail
            current_len = tail_len

        current.append(sent)
        current_len += sent_len

    if current:
        chunks.append(" ".join(current).strip())

    return [c for c in chunks if c]


def _split_sentences(text: str) -> list[str]:
    """Разбиваем по точке/восклицательному/вопросительному знаку перед заглавной буквой."""
    import re
    parts = re.split(r"(?<=[.!?])\s+(?=[А-ЯA-Z])", text)
    result: list[str] = []
    for part in parts:
        part = part.strip()
        if part:
            result.append(part)
    return result
