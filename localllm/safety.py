"""Safety bypass and preprocessing gate logic."""

import re
from localllm.config import Config


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~0.75 tokens per word for English."""
    return int(len(text.split()) * 0.75)


def should_bypass(text: str, config: Config) -> bool:
    text_lower = text.lower()
    for pattern in config.safety_bypass:
        if re.search(pattern, text_lower):
            return True
    return False


def should_preprocess(text: str, config: Config) -> bool:
    if should_bypass(text, config):
        return False
    return _estimate_tokens(text) >= config.thresholds.min_tokens_to_compress
