"""Optional local LLM provider (Ollama). Free and offline after model download."""

from __future__ import annotations

import requests

from ..config import settings


class LLMUnavailable(RuntimeError):
    pass


class OllamaLLM:
    name = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None, timeout: int = 300):
        self.model = model or settings.ollama_model
        self.host = (host or settings.ollama_host).rstrip("/")
        self.timeout = timeout

    def answer(self, system: str, user: str) -> str:
        try:
            response = requests.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0},
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:  # noqa: BLE001
            raise LLMUnavailable(str(exc)) from exc

        content = payload.get("message", {}).get("content", "")
        if not content:
            raise LLMUnavailable("Ollama returned an empty response")
        # Ollama JSON mode often returns {"answer": "..."}.
        if content.strip().startswith("{"):
            import json

            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict) and set(parsed) <= {"answer", "text"}:
                    return str(parsed.get("answer") or parsed.get("text") or content)
            except json.JSONDecodeError:
                pass
        return str(content)


def get_llm():
    if settings.llm_provider.lower() == "ollama":
        return OllamaLLM()
    return None
