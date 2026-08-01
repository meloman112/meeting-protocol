"""
Этап 2 (генерация): Генератор протокола.

Принимает объединённые факты и генерирует финальный протокол на узбекском.
Контекст: только сжатые данные (~1-3KB), влезает в любую маленькую модель.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from openai import OpenAI

from .llm import chat

_PROTOCOL_TEMPLATE = (Path(__file__).parent.parent / "prompts" / "protocol.txt").read_text(encoding="utf-8")


def _fmt_list(items: list[str], fallback: str = "ko‘rsatilmagan") -> str:
    if not items:
        return fallback
    return "\n".join(f"- {item}" for item in items)


def _fmt_tasks(tasks: list[dict]) -> str:
    if not tasks:
        return "ko‘rsatilmagan"
    lines = []
    for i, t in enumerate(tasks, 1):
        who = t.get("кто") or "—"
        what = t.get("задача") or "—"
        deadline = t.get("срок") or "ko‘rsatilmagan"
        lines.append(f"{i}. {who} — {what} — Muddat: {deadline}")
    return "\n".join(lines)


def generate_protocol(
    client: OpenAI,
    facts: dict[str, Any],
    *,
    model: str,
    max_tokens: int,
    meeting_date: str,
    place: str,
    chair: str,
    topic: str,
) -> str:
    prompt = _PROTOCOL_TEMPLATE.format(
        date=meeting_date,
        place=place,
        chair=chair,
        topic=topic,
        participants=_fmt_list(facts.get("участники", [])),
        decisions=_fmt_list(facts.get("решения", [])),
        tasks=_fmt_tasks(facts.get("поручения", [])),
        numbers=_fmt_list(facts.get("цифры", [])),
        topics=_fmt_list(facts.get("темы", [])),
        problems=_fmt_list(facts.get("проблемы", [])),
    )

    print(f"Генерирую протокол из {len(prompt):,} символов данных...")

    return chat(
        client,
        model=model,
        prompt=prompt,
        temperature=0.3,
        max_tokens=max_tokens,
        repetition_penalty=1.3,
    )
