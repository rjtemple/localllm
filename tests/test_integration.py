"""Integration tests — require running Ollama on localhost:11434."""

import asyncio
import json

import httpx
import pytest


def ollama_available() -> bool:
    try:
        resp = httpx.get("http://localhost:11434/api/tags", timeout=3.0)
        return resp.status_code == 200
    except (httpx.ConnectError, httpx.TimeoutException):
        return False


pytestmark = pytest.mark.skipif(
    not ollama_available(), reason="Ollama not running on localhost:11434"
)


@pytest.fixture(autouse=True)
def _reset_cascade():
    """Reset the singleton cascade so integration tests use a fresh instance."""
    import localllm

    localllm._cascade = None
    yield
    localllm._cascade = None


@pytest.mark.asyncio
async def test_classify_real():
    from localllm import classify

    result = await classify("Can you pick up milk on the way home?")
    assert "category" in result
    assert result["category"] in ("question", "request", "idea", "greeting", "fyi", "unknown")


@pytest.mark.asyncio
async def test_compress_real():
    """Test compress against live Ollama — verify model produces shorter output."""
    from localllm.client import OllamaClient

    client = OllamaClient("http://localhost:11434")
    from localllm.prompts import COMPRESS

    long_text = """
    Session started at 10am. Jason asked to build a local LLM preprocessing library.
    We designed a tiered architecture: fast tier uses Gemma E2B for classification,
    primary tier uses Gemma E4B for summarization, heavy tier uses DeepSeek R1 32B
    via MLX for complex reasoning. The cascade logic tries each tier in order with
    10-second timeouts and health checks. Safety bypass rules ensure that messages
    about money, deployments, credentials, or destructive operations skip local
    models entirely and go straight to Claude. The config lives in YAML at
    ~/.config/localllm/config.yaml. We implemented Claude Code hooks that fire on
    UserPromptSubmit to compress large prompts and on PreCompact to produce
    domain-aware summaries before context compaction.
    """ * 3

    # Call model directly (bypass cascade to avoid model-swap timing issues)
    result = await client.chat("gemma4:e4b", COMPRESS, long_text)
    assert len(result.content) > 0
    assert len(result.content) < len(long_text)


@pytest.mark.asyncio
async def test_should_preprocess_short():
    from localllm import should_preprocess

    assert should_preprocess("hello") is False


@pytest.mark.asyncio
async def test_should_preprocess_long():
    from localllm import should_preprocess

    assert should_preprocess("word " * 3000) is True
