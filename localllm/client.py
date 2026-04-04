"""HTTP clients for Ollama, OpenAI-compatible (MLX), and llama.cpp servers."""

import time
from dataclasses import dataclass

import httpx


HEALTH_CACHE_TTL = 30  # seconds
REQUEST_TIMEOUT = 30.0  # seconds (needs headroom for Ollama model swaps)


@dataclass
class ChatResult:
    content: str
    eval_seconds: float = 0.0
    tier: str = ""


class OllamaClient:
    def __init__(self, endpoint: str):
        self.endpoint = endpoint.rstrip("/")
        self._health_cache: tuple[bool, float] | None = None

    async def is_healthy(self) -> bool:
        if self._health_cache:
            healthy, ts = self._health_cache
            if time.monotonic() - ts < HEALTH_CACHE_TTL:
                return healthy
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.endpoint}/api/tags")
            healthy = resp.status_code == 200
        except (httpx.ConnectError, httpx.TimeoutException):
            healthy = False
        self._health_cache = (healthy, time.monotonic())
        return healthy

    async def chat(self, model: str, system_prompt: str, user_content: str) -> ChatResult:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "stream": False,
            "options": {"think": False},
        }
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.post(f"{self.endpoint}/api/chat", json=payload)
        data = resp.json()
        eval_ns = data.get("eval_duration", 0)
        return ChatResult(content=data["message"]["content"], eval_seconds=eval_ns / 1e9)


class OpenAIClient:
    def __init__(self, endpoint: str):
        self.endpoint = endpoint.rstrip("/")
        self._health_cache: tuple[bool, float] | None = None

    async def is_healthy(self) -> bool:
        if self._health_cache:
            healthy, ts = self._health_cache
            if time.monotonic() - ts < HEALTH_CACHE_TTL:
                return healthy
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.endpoint}/v1/models")
            healthy = resp.status_code == 200
        except (httpx.ConnectError, httpx.TimeoutException):
            healthy = False
        self._health_cache = (healthy, time.monotonic())
        return healthy

    async def chat(self, model: str, system_prompt: str, user_content: str) -> ChatResult:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.post(f"{self.endpoint}/v1/chat/completions", json=payload)
        data = resp.json()
        return ChatResult(content=data["choices"][0]["message"]["content"], eval_seconds=0.0)


def client_for_type(tier_type: str, endpoint: str) -> OllamaClient | OpenAIClient:
    if tier_type == "ollama":
        return OllamaClient(endpoint)
    elif tier_type in ("openai", "llama_cpp"):
        return OpenAIClient(endpoint)
    else:
        raise ValueError(f"Unknown tier type: {tier_type}")
