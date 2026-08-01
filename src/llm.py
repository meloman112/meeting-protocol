"""
Единый клиент к LLM через OpenAI-совместимый API.

Подходит и для MLX-сервера (mlx_lm.server), и для Ollama (/v1).
MLX: base_url = http://HOST:8080/v1
"""
from __future__ import annotations

from openai import OpenAI


def make_client(base_url: str, api_key: str = "not-needed") -> OpenAI:
    # MLX-серверу ключ не нужен, но клиент OpenAI требует непустую строку.
    return OpenAI(base_url=base_url, api_key=api_key, timeout=600.0)


def chat(
    client: OpenAI,
    *,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    enable_thinking: bool = False,
    repetition_penalty: float = 1.0,
    guided_json: dict | None = None,
) -> str:
    """Один user-запрос (Gemma не имеет system-роли — кладём всё в user).

    gemma-4-e4b — reasoning-модель: по умолчанию пишет «размышление» в поле
    reasoning и тратит на него токены, из-за чего content может остаться пустым.
    enable_thinking=False отключает это — content приходит сразу (быстрее и надёжнее).

    repetition_penalty>1.0 гасит зацикливание маленьких моделей в генерации.
    guided_json (JSON-схема) включает structured outputs vLLM — гарантированно
    валидный JSON нужной формы (убирает битые ответы на этапе извлечения).
    """
    extra_body: dict = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
    if repetition_penalty and repetition_penalty != 1.0:
        extra_body["repetition_penalty"] = repetition_penalty
    if guided_json is not None:
        extra_body["guided_json"] = guided_json
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=extra_body,
    )
    return (resp.choices[0].message.content or "").strip()
