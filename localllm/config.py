"""Configuration loader for localllm."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


DEFAULT_CONFIG_PATH = Path.home() / ".config" / "localllm" / "config.yaml"


@dataclass
class TierConfig:
    model: str
    endpoint: str
    type: str  # ollama, openai, llama_cpp
    args: Optional[str] = None


@dataclass
class Thresholds:
    min_tokens_to_compress: int = 2000
    max_summary_tokens: int = 500


@dataclass
class Config:
    tiers: dict[str, TierConfig] = field(default_factory=dict)
    cascade_order: list[str] = field(default_factory=list)
    thresholds: Thresholds = field(default_factory=Thresholds)
    safety_bypass: list[str] = field(default_factory=list)
    think: bool = False


_DEFAULTS = {
    "tiers": {
        "fast": {
            "model": "gemma4:e2b",
            "endpoint": "http://localhost:11434",
            "type": "ollama",
        },
        "primary": {
            "model": "gemma4:e4b",
            "endpoint": "http://localhost:11434",
            "type": "ollama",
        },
        "heavy": {
            "model": "mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit",
            "endpoint": "http://localhost:8080",
            "type": "openai",
        },
        "extra_heavy": {
            "model": "~/.local/share/llama-models/Qwen3.5-35B-A3B-UD-IQ3_XXS.gguf",
            "endpoint": "http://localhost:8081",
            "type": "llama_cpp",
            "args": "--ctx-size 16384 --n-gpu-layers 0 --mmap --flash-attn on --threads 8",
        },
        "pi": {
            "model": "gemma4:e2b",
            "endpoint": "http://100.94.241.89:11434",
            "type": "ollama",
        },
    },
    "cascade_order": ["fast", "primary", "heavy", "extra_heavy", "pi"],
    "thresholds": {"min_tokens_to_compress": 2000, "max_summary_tokens": 500},
    "safety_bypass": [
        "money|payment|invoice|billing",
        "deploy|production|release",
        "password|credential|secret|token",
        "delete|drop|destroy|rm -rf",
    ],
    "think": False,
}


def _parse_config(raw: dict) -> Config:
    tiers = {}
    for name, tier_data in raw.get("tiers", {}).items():
        tiers[name] = TierConfig(
            model=tier_data["model"],
            endpoint=tier_data["endpoint"],
            type=tier_data["type"],
            args=tier_data.get("args"),
        )

    thresholds_data = raw.get("thresholds", {})
    thresholds = Thresholds(
        min_tokens_to_compress=thresholds_data.get("min_tokens_to_compress", 2000),
        max_summary_tokens=thresholds_data.get("max_summary_tokens", 500),
    )

    return Config(
        tiers=tiers,
        cascade_order=raw.get("cascade_order", list(tiers.keys())),
        thresholds=thresholds,
        safety_bypass=raw.get("safety_bypass", []),
        think=raw.get("think", False),
    )


def load_config(path: str | Path | None = None) -> Config:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if config_path.exists():
        with open(config_path) as f:
            raw = yaml.safe_load(f) or {}
    else:
        raw = _DEFAULTS.copy()
    return _parse_config(raw)
