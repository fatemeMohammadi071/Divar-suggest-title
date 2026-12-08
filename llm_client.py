"""One chat request over plain HTTP to an OpenAI-compatible API: build it, send it, read the answer."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx2

from settings import Settings

SYSTEM_PROMPT = (
    "You write short, honest titles for classified ads on Divar. "
    "Reply with the title only, in Persian, in at most eight words."
)
TIMEOUT_SECONDS = 20.0


class LLMError(Exception):
    """The chat API did not give us a usable answer."""

    def __init__(self, status_code: int | None, message: str):
        super().__init__(f"{status_code}: {message}")
        self.status_code = status_code
        self.message = message


@dataclass
class ChatResult:
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    
def build_payload(model: str, ad_text: str, temperature: float = 0.4, max_tokens: int = 40) -> dict:
    ad_text = ad_text.strip()

    if not ad_text:
        raise ValueError("Advertisement text cannot be empty")

    return {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": ad_text
            }
        ],
        "temperature": temperature,
        "max_completion_tokens": max_tokens
    }
   
def post_chat(client: httpx2.Client, settings: Settings, payload: dict) -> tuple[dict, float]:
    url = settings.base_url.rstrip("/") + "/chat/completions"

    headers = {
        "Authorization": f"Bearer {settings.api_key}",
        "Content-Type": "application/json"
    }

    start_time = time.perf_counter()

    try:
        response = client.post(
            url,
            headers=headers,
            json=payload,
            timeout=TIMEOUT_SECONDS
        )
    except httpx2.TransportError as exc:
        raise LLMError(None, str(exc)) from exc

    end_time = time.perf_counter()
    latency_ms = round((end_time - start_time) * 1000, 1)

    if response.status_code != 200:
        try:
            error_data = response.json()
            message = error_data.get("error", {}).get("message")
        except (ValueError, AttributeError):
            message = None

        if not message:
            message = response.text

        raise LLMError(response.status_code, message)

    return response.json(), latency_ms


def parse_result(data: dict, latency_ms: float) -> ChatResult:
    choices = data.get("choices")

    if not isinstance(choices, list) or not choices:
        raise LLMError(None, "Response does not contain choices")

    choice = choices[0]
    message = choice.get("message") or {}

    text = (message.get("content") or "").strip()
    finish_reason = choice.get("finish_reason")

    usage = data.get("usage") or {}

    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)

    return ChatResult(
        text=text,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms
    )

