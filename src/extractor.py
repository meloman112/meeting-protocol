"""
Этап 1 (MAP): LLM-экстрактор фактов.

Для каждого чанка отправляем запрос через OpenAI-совместимый API (MLX/Ollama)
и получаем JSON с фактами на узбекском языке. При невалидном JSON — повтор.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from openai import OpenAI

from .llm import chat

_EXTRACT_PROMPT_TEMPLATE = (Path(__file__).parent.parent / "prompts" / "extract.txt").read_text(encoding="utf-8")

_EMPTY_FACTS: dict[str, Any] = {
    "участники": [],
    "решения": [],
    "поручения": [],
    "цифры": [],
    "темы": [],
    "проблемы": [],
}

# JSON-схема для structured outputs vLLM (guided_json): гарантирует валидный
# JSON нужной формы — модель физически не может вернуть мусор/обрезок.
_FACTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "участники": {"type": "array", "items": {"type": "string"}},
        "решения": {"type": "array", "items": {"type": "string"}},
        "поручения": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "кто": {"type": "string"},
                    "задача": {"type": "string"},
                    "срок": {"type": "string"},
                },
                "required": ["кто", "задача"],
            },
        },
        "цифры": {"type": "array", "items": {"type": "string"}},
        "темы": {"type": "array", "items": {"type": "string"}},
        "проблемы": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["участники", "решения", "поручения", "цифры", "темы", "проблемы"],
}


def _parse_json(text: str) -> dict[str, Any] | None:
    """Пытаемся достать JSON из ответа модели (она может добавить мусор до/после)."""
    text = text.strip()
    # на случай ```json ... ``` обёрток
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return None


def extract_facts_from_chunk(
    client: OpenAI,
    chunk: str,
    *,
    model: str,
    max_tokens: int = 1024,
    max_retries: int = 3,
    verbose: bool = False,
) -> dict[str, Any]:
    prompt = _EXTRACT_PROMPT_TEMPLATE.replace("{chunk}", chunk)

    for attempt in range(1, max_retries + 1):
        raw = chat(
            client,
            model=model,
            prompt=prompt,
            temperature=0.1,
            max_tokens=max_tokens,
            repetition_penalty=1.1,
            guided_json=_FACTS_SCHEMA,
        )
        result = _parse_json(raw)
        if result is not None:
            for key in _EMPTY_FACTS:
                if key not in result:
                    result[key] = []
                elif not isinstance(result[key], list):
                    result[key] = [result[key]] if result[key] else []
            return result

        if verbose:
            print(f"  [попытка {attempt}/{max_retries}] невалидный JSON, повтор...")

    if verbose:
        print("  [!] не удалось получить JSON, возвращаю пустые факты")
    return dict(_EMPTY_FACTS)
