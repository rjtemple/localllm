import os
import tempfile
import pytest
from pathlib import Path


def test_load_config_from_file():
    """Config loads tiers, thresholds, and safety rules from YAML."""
    from localllm.config import load_config

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("""
tiers:
  fast:
    model: "gemma4:e2b"
    endpoint: "http://localhost:11434"
    type: ollama
thresholds:
  min_tokens_to_compress: 2000
  max_summary_tokens: 500
safety_bypass:
  - money|payment
think: false
""")
        f.flush()
        config = load_config(f.name)

    assert config.tiers["fast"].model == "gemma4:e2b"
    assert config.tiers["fast"].type == "ollama"
    assert config.thresholds.min_tokens_to_compress == 2000
    assert config.think is False
    assert len(config.safety_bypass) == 1
    os.unlink(f.name)


def test_load_config_defaults():
    """Config falls back to sensible defaults when no file exists."""
    from localllm.config import load_config

    config = load_config("/nonexistent/path.yaml")
    assert "fast" in config.tiers
    assert config.thresholds.min_tokens_to_compress > 0
    assert config.think is False
