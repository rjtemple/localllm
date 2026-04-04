"""Tier cascade logic — try each tier in order, fall through on failure."""

import subprocess

from localllm.client import ChatResult, client_for_type
from localllm.config import Config
from localllm.prompts import CLASSIFY, SUMMARIZE, COMPRESS


TASK_PROMPTS = {
    "classify": CLASSIFY,
    "summarize": SUMMARIZE,
    "compress": COMPRESS,
}

TASK_STARTING_TIER = {
    "classify": "fast",
    "summarize": "primary",
    "compress": "primary",
}


class Cascade:
    def __init__(self, config: Config):
        self.config = config

    def _cascade_order_from(self, starting_tier: str) -> list[str]:
        order = self.config.cascade_order
        if starting_tier in order:
            idx = order.index(starting_tier)
            return order[idx:] + order[:idx]
        return order

    def _is_tier_available(self, tier_name: str) -> bool:
        tier = self.config.tiers.get(tier_name)
        if not tier:
            return False
        if tier.type == "llama_cpp":
            try:
                result = subprocess.run(
                    ["pgrep", "-f", "llama-server"],
                    capture_output=True,
                    timeout=2,
                )
                return result.returncode == 0
            except (subprocess.TimeoutExpired, FileNotFoundError):
                return False
        return True

    async def run(self, task: str, text: str) -> ChatResult:
        prompt = TASK_PROMPTS.get(task, COMPRESS)
        starting_tier = TASK_STARTING_TIER.get(task, "primary")
        order = self._cascade_order_from(starting_tier)

        for tier_name in order:
            if not self._is_tier_available(tier_name):
                continue

            tier = self.config.tiers[tier_name]
            client = client_for_type(tier.type, tier.endpoint)

            if not await client.is_healthy():
                continue

            try:
                result = await client.chat(tier.model, prompt, text)
                result.tier = tier_name
                return result
            except Exception:
                continue

        return ChatResult(content=text, eval_seconds=0.0, tier="passthrough")
