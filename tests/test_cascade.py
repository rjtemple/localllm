import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from localllm.client import ChatResult
from localllm.config import load_config


@pytest.mark.asyncio
async def test_cascade_uses_assigned_tier_first():
    """Cascade tries the assigned tier before falling back."""
    from localllm.cascade import Cascade

    config = load_config()
    cascade = Cascade(config)

    mock_client = AsyncMock()
    mock_client.is_healthy = AsyncMock(return_value=True)
    mock_client.chat = AsyncMock(return_value=ChatResult(content="routine", eval_seconds=0.5, tier="fast"))

    with patch("localllm.cascade.client_for_type", return_value=mock_client):
        result = await cascade.run("classify", "hello world")

    assert result.content == "routine"
    mock_client.chat.assert_called_once()


@pytest.mark.asyncio
async def test_cascade_falls_back_on_failure():
    """When assigned tier fails, cascade tries next tier."""
    from localllm.cascade import Cascade

    config = load_config()
    cascade = Cascade(config)

    fail_client = AsyncMock()
    fail_client.is_healthy = AsyncMock(return_value=False)

    ok_client = AsyncMock()
    ok_client.is_healthy = AsyncMock(return_value=True)
    ok_client.chat = AsyncMock(return_value=ChatResult(content="result", eval_seconds=1.0, tier="primary"))

    call_count = 0
    def mock_client_for_type(tier_type, endpoint):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return fail_client
        return ok_client

    with patch("localllm.cascade.client_for_type", side_effect=mock_client_for_type):
        result = await cascade.run("classify", "hello world")

    assert result.content == "result"


@pytest.mark.asyncio
async def test_cascade_returns_passthrough_when_all_fail():
    """When all tiers fail, return the original text."""
    from localllm.cascade import Cascade

    config = load_config()
    cascade = Cascade(config)

    fail_client = AsyncMock()
    fail_client.is_healthy = AsyncMock(return_value=False)

    with patch("localllm.cascade.client_for_type", return_value=fail_client):
        result = await cascade.run("compress", "original text here")

    assert result.content == "original text here"
    assert result.tier == "passthrough"
