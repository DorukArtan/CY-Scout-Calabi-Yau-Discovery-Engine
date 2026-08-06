from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from ipaddress import ip_address

from cy_scout.config import DEFAULT_FOUNDRY_CHAT_MODEL


class FoundryUnavailable(RuntimeError):
    """Raised when Foundry Local is not configured or cannot be reached."""


class FoundryLocalClient:
    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        self.base_url = (base_url or os.getenv("FOUNDRY_LOCAL_BASE_URL", "")).rstrip("/")
        self.model = model or os.getenv(
            "FOUNDRY_LOCAL_MODEL",
            DEFAULT_FOUNDRY_CHAT_MODEL,
        )
        if not self.base_url or not self.model:
            raise FoundryUnavailable("Foundry Local environment variables are not configured.")
        parsed_url = urllib.parse.urlparse(self.base_url)
        if (
            parsed_url.scheme not in {"http", "https"}
            or parsed_url.username is not None
            or parsed_url.password is not None
            or not _is_loopback_host(parsed_url.hostname)
        ):
            raise FoundryUnavailable(
                "Foundry Local base URL must use HTTP(S) on a loopback host."
            )

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 350,
    ) -> str:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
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
        except (
            OSError,
            TimeoutError,
            UnicodeError,
            urllib.error.URLError,
            json.JSONDecodeError,
        ) as exc:
            raise FoundryUnavailable(str(exc)) from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise FoundryUnavailable(
                "Foundry response did not match chat completion format."
            ) from exc
        if not isinstance(content, str) or not content.strip():
            raise FoundryUnavailable("Foundry response content must be non-empty text.")
        return content.strip()


def _is_loopback_host(hostname: str | None) -> bool:
    if hostname is None:
        return False
    if hostname.lower() == "localhost":
        return True
    try:
        return ip_address(hostname).is_loopback
    except ValueError:
        return False
