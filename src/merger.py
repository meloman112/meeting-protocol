"""
Мёрж и дедупликация фактов из всех чанков.

Стратегия:
- участники / темы / проблемы / цифры / решения: объединяем, убираем полные дубли
- поручения: дедупликация по (кто, задача)
"""
from __future__ import annotations

from typing import Any


def _normalize(s: str) -> str:
    return " ".join(s.lower().split())


def merge_facts(all_facts: list[dict[str, Any]]) -> dict[str, Any]:
    seen_simple: dict[str, set[str]] = {
        "участники": set(),
        "решения": set(),
        "цифры": set(),
        "темы": set(),
        "проблемы": set(),
    }
    merged: dict[str, Any] = {k: [] for k in seen_simple}
    merged["поручения"] = []
    seen_tasks: set[tuple[str, str]] = set()

    for facts in all_facts:
        for key in seen_simple:
            for item in facts.get(key, []):
                item = str(item).strip()
                if not item:
                    continue
                norm = _normalize(item)
                if norm not in seen_simple[key]:
                    seen_simple[key].add(norm)
                    merged[key].append(item)

        for task in facts.get("поручения", []):
            if not isinstance(task, dict):
                continue
            who = str(task.get("кто", "")).strip()
            what = str(task.get("задача", "")).strip()
            deadline = str(task.get("срок", "")).strip()
            key_t = (_normalize(who), _normalize(what))
            if key_t not in seen_tasks and (who or what):
                seen_tasks.add(key_t)
                merged["поручения"].append({"кто": who, "задача": what, "срок": deadline})

    return merged
