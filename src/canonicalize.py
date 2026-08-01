"""
Этап REDUCE-1: канонизация участников.

Из-за шумного транскрипта один и тот же человек встречается в разных
искажённых написаниях ("G‘olibji" / "Golib" / "Ғолиб"). Детерминированный
дедуп их не сольёт. Поэтому один LLM-вызов с ОБЩИМ списком всех упоминаний:
модель группирует варианты, привязывает должности и помечает сомнительные имена.

Возвращает список строк (узб.) для подстановки в протокол вместо сырых участников.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from openai import OpenAI

from .llm import chat

_PROMPT = (Path(__file__).parent.parent / "prompts" / "canonicalize.txt").read_text(encoding="utf-8")

# guided_json: вынуждаем модель вернуть именно JSON-массив строк
_LIST_SCHEMA = {"type": "array", "items": {"type": "string"}}


def _parse_list(text: str) -> list[str] | None:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if not m:
            return None
        try:
            data = json.loads(m.group())
        except json.JSONDecodeError:
            return None
    if isinstance(data, list):
        return [str(x).strip() for x in data if str(x).strip()]
    return None


def canonicalize_participants(
    client: OpenAI,
    participants: list[str],
    *,
    model: str,
    max_tokens: int = 1024,
    max_retries: int = 2,
    verbose: bool = False,
) -> list[str]:
    if not participants:
        return []

    raw_list = "\n".join(f"- {p}" for p in participants)
    prompt = _PROMPT.replace("{participants}", raw_list)

    for attempt in range(1, max_retries + 1):
        raw = chat(client, model=model, prompt=prompt, temperature=0.1, max_tokens=max_tokens,
                   repetition_penalty=1.3, guided_json=_LIST_SCHEMA)
        result = _parse_list(raw)
        if result is not None:
            return result
        if verbose:
            print(f"  [канонизация: попытка {attempt}/{max_retries}] невалидный ответ")

    # фолбэк: возвращаем исходный список как есть
    if verbose:
        print("  [!] канонизация не удалась — оставляю исходный список участников")
    return participants
