import json
from unittest.mock import AsyncMock, patch
from click.testing import CliRunner

from localllm.client import ChatResult


def test_cli_classify():
    from localllm.cli import cli

    mock_cascade = AsyncMock()
    mock_cascade.run = AsyncMock(
        return_value=ChatResult(content='{"category": "request", "urgency": "low"}', tier="fast")
    )

    runner = CliRunner()
    with patch("localllm.get_cascade", return_value=mock_cascade):
        result = runner.invoke(cli, ["classify", "Can you pick up milk?"])

    assert result.exit_code == 0
    output = json.loads(result.output)
    assert output["category"] == "request"


def test_cli_compress_stdin():
    from localllm.cli import cli

    mock_cascade = AsyncMock()
    mock_cascade.run = AsyncMock(
        return_value=ChatResult(content="Dense brief.", tier="primary")
    )

    runner = CliRunner()
    with patch("localllm.get_cascade", return_value=mock_cascade):
        result = runner.invoke(cli, ["compress"], input="Very long text here")

    assert result.exit_code == 0
    assert "Dense brief." in result.output
