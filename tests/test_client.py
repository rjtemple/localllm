# tests/test_client.py
import json
from unittest.mock import AsyncMock, patch

import pytest


@pytest.mark.asyncio
async def test_ollama_chat_sends_think_false():
    """Ollama client sends think: false and parses response."""
    from localllm.client import OllamaClient

    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = lambda: {
        "message": {"content": "routine"},
        "eval_duration": 500_000_000,
    }

    with patch("httpx.AsyncClient.post", return_value=mock_response) as mock_post:
        client = OllamaClient("http://localhost:11434")
        result = await client.chat("gemma4:e2b", "classify this", "hello")

    call_args = mock_post.call_args
    body = call_args.kwargs.get("json") or call_args[1].get("json")
    assert body["options"]["think"] is False
    assert body["stream"] is False
    assert result.content == "routine"


@pytest.mark.asyncio
async def test_openai_chat_parses_response():
    """OpenAI-compatible client (MLX) parses chat completion response."""
    from localllm.client import OpenAIClient

    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = lambda: {
        "choices": [{"message": {"content": "summary here"}}],
        "usage": {"completion_tokens": 10},
    }

    with patch("httpx.AsyncClient.post", return_value=mock_response) as mock_post:
        client = OpenAIClient("http://localhost:8080")
        result = await client.chat("default_model", "summarize", "long text")

    assert result.content == "summary here"


@pytest.mark.asyncio
async def test_health_check_caches():
    """Health check result is cached for 30s."""
    from localllm.client import OllamaClient

    mock_response = AsyncMock()
    mock_response.status_code = 200

    with patch("httpx.AsyncClient.get", return_value=mock_response) as mock_get:
        client = OllamaClient("http://localhost:11434")
        result1 = await client.is_healthy()
        result2 = await client.is_healthy()

    assert result1 is True
    assert result2 is True
    assert mock_get.call_count == 1  # second call used cache
