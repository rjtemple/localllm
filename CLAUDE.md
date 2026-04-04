# CLAUDE.md — LocalLLM

## What This Is

LocalLLM is a local model preprocessing layer for Claude Code. It reduces API token burn by compressing large prompts through local models (Ollama, llama.cpp) before they reach Claude. It also includes a retrospective analyzer that classifies past Claude usage into what could be automated.

## How It's Wired In

Two Claude Code hooks in `~/.claude/settings.json`:

- **UserPromptSubmit** → `hooks/localllm-preprocess.sh` — fires on every prompt. If >2,000 tokens, compresses via local model and injects a `systemMessage` with the summary.
- **PreCompact** → `hooks/localllm-precompact.sh` — fires before context compression. Produces domain-aware summary so critical state survives compaction.

Both hooks are non-blocking. If local models are unavailable, they return `{}` (no-op).

## Project Structure

```
localllm/           Python package
  __init__.py        Public API: classify(), summarize(), compress(), should_preprocess()
  cascade.py         Tier cascade — tries models in order, falls through on failure
  client.py          HTTP clients for Ollama + OpenAI-compatible APIs
  cli.py             CLI: classify, summarize, compress, retrospective
  config.py          YAML config loader (~/.config/localllm/config.yaml)
  prompts.py         System prompts for each task
  safety.py          Bypass rules — sensitive content skips local models
  retrospective.py   Usage analyzer — scans Claude session data
hooks/               Shell hooks for Claude Code integration
tests/               pytest suite (unit + integration)
config.yaml          Default tier config (Ollama + llama.cpp)
install.sh           One-command setup script
```

## Tier Cascade

Models are tried in order. If one fails or is unhealthy, the next is tried:

1. **fast** — Gemma 4 E2B (Ollama, localhost:11434) — classification, triage
2. **primary** — Gemma 4 E4B (Ollama, localhost:11434) — summarization, compression
3. **heavy** — Qwen 3.5 35B (llama.cpp, localhost:8081) — complex tasks
4. **passthrough** — original text returned unchanged (never blocks)

Config: `~/.config/localllm/config.yaml` (symlinked from `config.yaml` in repo root)

## Key Commands

```bash
# Run all unit tests
pytest tests/ -v -k "not integration"

# Run integration tests (needs Ollama running with gemma4 models)
pytest tests/ -v

# Smoke test
python -m localllm.cli classify "test message"
python -m localllm.cli compress "some long text..."

# Analyze Claude usage patterns
python -m localllm.cli retrospective --days 30

# Reinstall / re-link config + hooks
bash install.sh
```

## Safety Rules

These patterns **bypass local models entirely** (go straight to Claude):
- `money|payment|invoice|billing`
- `deploy|production|release`
- `password|credential|secret|token`
- `delete|drop|destroy|rm -rf`

Configured in `config.yaml` under `safety_bypass`. Add patterns as needed.

## Adding a New Tier

1. Edit `config.yaml` — add tier under `tiers:` with model, endpoint, type (ollama/openai/llama_cpp)
2. Add tier name to `cascade_order` list
3. Test: `python -m localllm.cli classify "hello"` — check which tier responds

## Retrospective Analyzer

Scans Claude Code session data from `~/.claude/`:
- `history.jsonl` — global prompt index
- `projects/<project>/*.jsonl` — full session transcripts with tool calls
- `file-history/` — file edit records
- `sessions/` — session metadata
- Anthropic API usage (if `ANTHROPIC_API_KEY` is set)

Classifies interactions into:
1. **Deterministic** — could be a Python script (file search, grep, git ops, JSON transforms)
2. **Local LLM** — could run on Ollama (summarization, classification, simple Q&A)
3. **Claude-required** — actually needs Claude (architecture, complex debugging, multi-file refactors)

## Development

- Python 3.10+
- Dependencies: `pip install -r requirements.txt`
- All async code uses `httpx` for HTTP, `asyncio` for concurrency
- Tests use `unittest.mock.patch` for unit tests, real Ollama for integration tests
- Health checks are cached 30s to avoid hammering endpoints
- `think: false` on all Ollama calls for speed (disables chain-of-thought)
