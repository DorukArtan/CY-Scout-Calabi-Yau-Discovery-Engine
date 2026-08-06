from __future__ import annotations

import json
import os
import re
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
        thinking_requested = _requests_thinking(messages)
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "top_p": 0.95 if thinking_requested else 0.8,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        request_timeout = 90 if thinking_requested else 60
        try:
            with urllib.request.urlopen(request, timeout=request_timeout) as response:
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
        return _final_answer_content(
            content,
            require_final_marker=thinking_requested,
        )


def _final_answer_content(
    content: str,
    *,
    require_final_marker: bool = False,
) -> str:
    """Hide complete Qwen thinking blocks and return only the final answer."""
    remaining = content.strip()
    removed_thinking_block = False
    while re.match(r"^<think>", remaining, flags=re.IGNORECASE):
        block = re.match(
            r"^<think>.*?</think>\s*",
            remaining,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if block is None:
            raise FoundryUnavailable(
                "Foundry response ended before the thinking block was complete."
            )
        removed_thinking_block = True
        remaining = remaining[block.end() :].strip()
    final_block = re.search(
        r"<final>\s*(.*?)\s*</final>\s*$",
        remaining,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if final_block is not None:
        remaining = final_block.group(1).strip()
    else:
        final_markers = list(
            re.finditer(
                r"(?:^|\n)\s*SON_YANIT:\s*",
                remaining,
                flags=re.IGNORECASE,
            )
        )
        if final_markers:
            remaining = remaining[final_markers[-1].end() :].strip()
    if (
        require_final_marker
        and final_block is None
        and not final_markers
        and not removed_thinking_block
    ):
        raise FoundryUnavailable(
            "Foundry thinking response did not contain a final-answer marker."
        )
    if not remaining:
        raise FoundryUnavailable("Foundry response did not contain a final answer.")
    if re.search(r"</?think>", remaining, flags=re.IGNORECASE):
        raise FoundryUnavailable("Foundry response exposed an unexpected thinking tag.")
    if re.search(r"</?final>", remaining, flags=re.IGNORECASE):
        raise FoundryUnavailable("Foundry response exposed an unexpected final tag.")
    return remaining


def _requests_thinking(messages: list[dict]) -> bool:
    for message in messages:
        if message.get("role") != "system":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        return content.lstrip().startswith("/think")
    return False


def _is_loopback_host(hostname: str | None) -> bool:
    if hostname is None:
        return False
    if hostname.lower() == "localhost":
        return True
    try:
        return ip_address(hostname).is_loopback
    except ValueError:
        return False
