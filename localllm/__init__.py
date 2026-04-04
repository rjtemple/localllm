"""LocalLLM — local preprocessing to reduce Claude token burn."""

import json

from localllm.cascade import Cascade
from localllm.config import load_config
from localllm.safety import should_bypass, should_preprocess as _should_preprocess

__version__ = "0.1.0"

_cascade: Cascade | None = None


def get_cascade() -> Cascade:
    global _cascade
    if _cascade is None:
        _cascade = Cascade(load_config())
    return _cascade


async def classify(text: str) -> dict:
    result = await get_cascade().run("classify", text)
    try:
        return json.loads(result.content)
    except json.JSONDecodeError:
        return {"category": "unknown", "urgency": "low", "raw": result.content}


async def summarize(text: str) -> str:
    result = await get_cascade().run("summarize", text)
    return result.content


async def compress(text: str) -> str:
    result = await get_cascade().run("compress", text)
    return result.content


def should_preprocess(text: str) -> bool:
    config = load_config()
    return _should_preprocess(text, config)
