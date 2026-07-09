from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


class FoundryUnavailable(RuntimeError):
    """Raised when Foundry Local is not configured or cannot be reached."""


class FoundryLocalClient:
    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        self.base_url = (base_url or os.getenv("FOUNDRY_LOCAL_BASE_URL", "")).rstrip("/")
        self.model = model or os.getenv("FOUNDRY_LOCAL_MODEL", "")
        if not self.base_url or not self.model:
            raise FoundryUnavailable("Foundry Local environment variables are not configured.")

    def chat(self, messages: list[dict], temperature: float = 0.2) -> str:
        payload = json.dumps(
            {"model": self.model, "messages": messages, "temperature": temperature}
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise FoundryUnavailable(str(exc)) from exc
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise FoundryUnavailable(
                "Foundry response did not match chat completion format."
            ) from exc
