"""Real local models through Ollama's HTTP API. This is the only model provider."""

from __future__ import annotations

import ipaddress
import json
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from src import config

CONTEXT_TOKENS = 8_192


class ModelError(RuntimeError):
    """The model could not give a usable reply, worded for the person using the app."""


@dataclass(frozen=True)
class Reply:
    data: dict[str, Any]
    seconds: float


def _local_url(url: str) -> str:
    parts = urlsplit(url)
    host = parts.hostname or ""
    try:
        local = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = False
    if parts.scheme != "http" or not local or parts.username or parts.path.strip("/") or parts.query:
        raise ValueError("The Ollama address must be on this computer, for example http://127.0.0.1:11434")
    return url.rstrip("/")


class Ollama:
    def __init__(self, url: str = config.OLLAMA_URL, allowed: list[str] | None = None,
                 transport: httpx.BaseTransport | None = None):
        self.allowed = allowed or config.MODELS
        # trust_env=False keeps prompts away from any system-wide proxy.
        self._client = httpx.Client(base_url=_local_url(url), timeout=5, trust_env=False, transport=transport)
        self._can_think: dict[str, bool] = {}

    def _call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self._client.request(method, path, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ModelError("Stu could not reach Ollama. Is the Ollama app open?") from exc
        except httpx.TimeoutException as exc:
            raise ModelError("The model took too long to reply.") from exc
        except httpx.HTTPError as exc:
            raise ModelError(f"There was a connection problem with Ollama ({type(exc).__name__}).") from exc
        if response.status_code == 404:
            raise ModelError("Ollama does not have this model installed.")
        if response.status_code != 200:
            raise ModelError(f"Ollama returned an error (HTTP {response.status_code}).")
        try:
            body = response.json()
        except ValueError as exc:
            raise ModelError("Ollama returned an unreadable reply.") from exc
        if not isinstance(body, dict):
            raise ModelError("Ollama returned an unexpected reply.")
        return body

    def installed(self) -> dict[str, dict[str, Any]]:
        """Allowed models that are installed, with their details."""
        models = self._call("GET", "/api/tags").get("models") or []
        found = {m["name"]: m for m in models if isinstance(m, dict) and isinstance(m.get("name"), str)}
        self._can_think = {name: "thinking" in (m.get("capabilities") or []) for name, m in found.items()}
        return {name: found[name] for name in self.allowed if name in found}

    def version(self) -> str:
        return str(self._call("GET", "/api/version").get("version"))

    def ask(self, model: str, system: str, user: str, schema: dict[str, Any], timeout_s: float = 180) -> Reply:
        """One request for JSON that follows `schema`. Thinking is turned off so every model gets the same treatment."""
        if model not in self.allowed:
            raise ModelError(f"“{model}” is not on Stu's list of allowed models.")
        if model not in self._can_think:
            self.installed()
        payload: dict[str, Any] = {
            "model": model, "stream": False, "keep_alive": "10m", "format": schema,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "seed": config.SEED, "num_predict": 700, "num_ctx": CONTEXT_TOKENS},
        }
        if self._can_think.get(model):
            payload["think"] = False
        start = time.monotonic()
        body = self._call("POST", "/api/chat", json=payload, timeout=httpx.Timeout(timeout_s, connect=5))
        seconds = time.monotonic() - start
        message = body.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        try:
            data = json.loads(text or "")
        except ValueError as exc:
            raise ModelError("The model's reply was not valid JSON.") from exc
        if not isinstance(data, dict):
            raise ModelError("The model's reply had the wrong shape.")
        return Reply(data, seconds)

    def release(self, model: str) -> None:
        """Free the model's memory."""
        try:
            self._call("POST", "/api/generate", json={"model": model, "keep_alive": 0})
        except ModelError:
            pass
