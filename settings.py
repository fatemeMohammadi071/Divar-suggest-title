"""Settings for the chat service, read from environment variables so no key lives in the code."""

from __future__ import annotations

import os
from dataclasses import dataclass


class SettingsError(Exception):
    """A required environment variable is missing or empty."""


@dataclass
class Settings:
    base_url: str
    api_key: str
    model: str


def load_settings() -> Settings:
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()

    if not base_url:
        raise SettingsError("LLM_BASE_URL is missing or empty")

    if not api_key:
        raise SettingsError("LLM_API_KEY is missing or empty")

    if not model:
        raise SettingsError("LLM_MODEL is missing or empty")

    base_url = base_url.rstrip("/")

    if not base_url:
        raise SettingsError("LLM_BASE_URL is missing or empty")

    return Settings(
        base_url=base_url,
        api_key=api_key,
        model=model
    )
