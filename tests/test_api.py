import pytest
from unittest.mock import AsyncMock, patch

from localllm.client import ChatResult


@pytest.mark.asyncio
async def test_classify_returns_parsed_json():
    from localllm import classify

    mock_cascade = AsyncMock()
    mock_cascade.run = AsyncMock(
        return_value=ChatResult(content='{"category": "request", "urgency": "low"}', tier="fast")
    )

    with patch("localllm.get_cascade", return_value=mock_cascade):
        result = await classify("Can you pick up milk?")

    assert result["category"] == "request"
    assert result["urgency"] == "low"


@pytest.mark.asyncio
async def test_summarize_returns_text():
    from localllm import summarize

    mock_cascade = AsyncMock()
    mock_cascade.run = AsyncMock(
        return_value=ChatResult(content="Short summary here.", tier="primary")
    )

    with patch("localllm.get_cascade", return_value=mock_cascade):
        result = await summarize("Very long text " * 500)

    assert result == "Short summary here."


@pytest.mark.asyncio
async def test_compress_returns_text():
    from localllm import compress

    mock_cascade = AsyncMock()
    mock_cascade.run = AsyncMock(
        return_value=ChatResult(content="Dense brief.", tier="primary")
    )

    with patch("localllm.get_cascade", return_value=mock_cascade):
        result = await compress("Very long context " * 500)

    assert result == "Dense brief."


def test_should_preprocess_delegates_to_safety():
    from localllm import should_preprocess

    assert should_preprocess("hi") is False
    assert should_preprocess("word " * 3000) is True
