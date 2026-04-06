# LocalLLM

**Cut your Claude API bill by 50-60% by routing work to where it actually belongs.**

LocalLLM sits between you and Claude Code. It automatically compresses large prompts through local models before they hit the API, and includes a retrospective analyzer that shows you which of your Claude interactions could have been a Python script instead.

## The Problem

Most Claude Code sessions include a mix of:
- **Stuff that needs Claude** — architecture decisions, complex debugging, nuanced code review
- **Stuff a local model can handle** — summarization, classification, text reformatting, commit messages
- **Stuff that doesn't need an LLM at all** — file search, grep, git status, JSON transforms, regex

You're paying Claude prices for all three. LocalLLM fixes that.

## How It Works

### Automatic Prompt Compression

LocalLLM hooks into Claude Code's `UserPromptSubmit` event. When you paste a large block of text (logs, docs, code dumps), it compresses it through a local model first:

```
You paste 4,000 tokens of log output
    ↓
LocalLLM compresses to ~800 tokens via local models (free, instant)
    ↓
Claude sees a dense summary instead of raw logs
    ↓
You save 80% of those input tokens
```

It also hooks into `PreCompact` — when Claude Code compresses your conversation to stay within context limits, LocalLLM produces a domain-aware summary so critical decisions and code state survive compaction instead of being lost.

### Intelligent Tier Cascade (Ollama + MLX)

LocalLLM tries the fastest/cheapest model first, falling back through heavier tiers:

```
Request
  ↓
Gemma 4 E2B (2.3B, Ollama, ~50ms) — great for fast filtering/classification
  ↓ (if needed)
Gemma 4 E4B (4.5B, Ollama, ~200ms) — solid for summarization/reformatting
  ↓ (if needed)
DeepSeek-R1-Distill-Qwen-32B (32B, MLX on Apple Silicon, ~3s) — complex reasoning
  ↓ (if needed)
Passthrough (original text, no savings but never blocks)
```

Each tier is optimized for its tier:
- **Fast (E2B)**: Classification, filtering, quick decisions
- **Primary (E4B)**: Summarization, text reformatting, commit messages
- **Heavy (DeepSeek-32B)**: Complex analysis, detailed code review, nuanced reasoning

**It never blocks.** If every model is down, your prompt passes through unchanged. Worst case is zero savings, not a broken workflow.

#### Performance Characteristics

Typical token compression times on M3 Max:
- **E2B**: 50–100ms per request (instant)
- **E4B**: 150–300ms per request (very fast)
- **DeepSeek-32B (MLX)**: 3–10s per request (accurate, slower)
- **DeepSeek-R1 reasoning**: 30–60s with reasoning tokens (most accurate)

### Safety Gates

Sensitive content **never touches local models**:
- Financial data (money, payments, invoices)
- Deployment commands (deploy, production, release)
- Credentials (passwords, tokens, secrets)
- Destructive operations (delete, drop, destroy)

These patterns bypass preprocessing entirely and go straight to Claude.

### Retrospective Analyzer

The killer feature. Run it after a month of Claude Code usage:

```bash
python -m localllm.cli retrospective --days 30
```

It scans your Claude Code session history and classifies every interaction:

```
=== LocalLLM Retrospective (last 30 days) ===

Sessions analyzed: 47    Total interactions: 312

BUCKET BREAKDOWN:
  Deterministic (automate with Python)  89  (28%)  ~$12.40
  Local LLM (Ollama can handle this)    94  (30%)  ~$14.80
  Claude-required (worth the cost)     129  (42%)  ~$22.10

TOP DETERMINISTIC CANDIDATES:
  1. git status + diff checks           — 31 occurrences
  2. File search / grep patterns        — 22 occurrences
  3. JSON/YAML config transforms        — 18 occurrences

TOP LOCAL LLM CANDIDATES:
  1. Summarize long output/logs         — 34 occurrences
  2. Classify/triage messages           — 26 occurrences
  3. Commit message drafting            — 15 occurrences

POTENTIAL MONTHLY SAVINGS: $27.20 (58%)
```

It tells you exactly where your money is going and what to automate. The classifier runs on your local Ollama — eating its own dog food.

### Monitor Dashboard

A real-time dashboard that visualizes your Claude Code usage, LocalLLM savings, and detects anomalies — all running locally in your browser.

```bash
python -m localllm.cli monitor
```

This opens a dark-themed dashboard at `http://localhost:8741` with:

- **Live stats** — requests, tokens, cost, and savings ticking in real-time
- **Bucket breakdown** — donut chart showing what needed Claude vs what could've been local or scripted
- **Cascade health** — green/red status for each model tier with latency
- **Incident detection** — token explosions, retry loops, cascade failures, cost spikes
- **Timeline** — tokens, cost, and savings plotted over time
- **Session explorer** — drill into any session to see its event breakdown
- **Lookback** — switch between 1 hour, today, 7 days, or 30 days of history

On first launch it backfills from your existing Claude Code session files, so you get historical data immediately.

```bash
# Run as a background daemon
python -m localllm.cli monitor --daemon

# Check status
python -m localllm.cli monitor --status

# Stop the daemon
python -m localllm.cli monitor --stop
```

Data is stored in SQLite at `~/.local/share/localllm/monitor.db`. Everything stays on your machine.

## Quickstart

```bash
git clone https://github.com/jasontemple/localllm.git
cd localllm
bash install.sh
```

The installer:
1. Installs [Ollama](https://ollama.com) if missing
2. Pulls Gemma 4 models (E2B + E4B)
3. Installs Python dependencies
4. Symlinks config to `~/.config/localllm/config.yaml`
5. Wires Claude Code hooks into `~/.claude/settings.json`
6. Runs tests to verify everything works

**Requirements**: Linux, Python 3.10+, ~4GB disk for models

## Usage

### As Claude Code Hooks (automatic)

After `install.sh`, it just works. Every prompt over 500 tokens gets compressed automatically. You'll see the savings in shorter context usage.

### CLI

```bash
# Classify a message
python -m localllm.cli classify "Can you review the auth module for security issues?"
# → {"category": "request", "urgency": "high"}

# Summarize text
python -m localllm.cli summarize "$(cat long-meeting-notes.txt)"

# Compress for context injection
echo "huge log output..." | python -m localllm.cli compress

# Analyze your Claude usage (with real session data)
python -m localllm.cli retrospective --days 30

# Demo mode — showcase LocalLLM without real data
python -m localllm.cli retrospective --demo

# Generate an HTML client report (anonymized)
python -m localllm.cli retrospective --demo --anonymize --format html -o client_report.html

# Launch the monitor dashboard
python -m localllm.cli monitor
```

#### Retrospective Options

- `--days N` — Analyze last N days (default: 30)
- `--demo` — Use synthetic demo data instead of real Claude sessions
- `--anonymize` — Strip prompts for client presentations (shows only categories/patterns)
- `--format text|html` — Output as text or styled HTML report
- `--output FILE` — Save to file (text defaults to stdout, HTML defaults to `localllm_report.html`)

### Python API

```python
import localllm

# Classify
result = await localllm.classify("Deploy the new auth service to staging")
# {"category": "request", "urgency": "high"}

# Summarize (20-30% of original length)
summary = await localllm.summarize(long_text)

# Compress (dense brief for AI context)
brief = await localllm.compress(conversation_log)

# Check if text should be preprocessed
if localllm.should_preprocess(text):
    text = await localllm.compress(text)
```

## Configuration

Config lives at `~/.config/localllm/config.yaml`:

```yaml
tiers:
  # Fast tier — for quick filtering/classification
  fast:
    model: "gemma4:e2b"
    endpoint: "http://localhost:11434"
    type: ollama
  
  # Primary tier — for summarization/reformatting
  primary:
    model: "gemma4:e4b"
    endpoint: "http://localhost:11434"
    type: ollama
  
  # Heavy tier — for complex reasoning/analysis
  heavy:
    model: "mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit"
    endpoint: "http://localhost:8080"
    type: openai

cascade_order: [fast, primary, heavy]

thresholds:
  min_tokens_to_compress: 500    # minimum tokens to trigger compression
  max_summary_tokens: 500

safety_bypass:
  - money|payment|invoice|billing
  - deploy|production|release
  - password|credential|secret|token
  - delete|drop|destroy|rm -rf
```

### Default Tiers (Ollama + MLX)

- **fast**: Gemma 4 E2B (2.3B) via Ollama on localhost:11434
- **primary**: Gemma 4 E4B (4.5B) via Ollama on localhost:11434
- **heavy**: DeepSeek-R1-Distill-Qwen-32B (32B) via MLX on localhost:8080 (Apple Silicon)

### Running the Services

```bash
# Start Ollama (serves fast + primary tiers)
ollama serve &

# Start MLX server (serves heavy tier) — auto-starts via launchd
mlx-service.sh start

# Or manually:
./mlx.sh &
```

### Adding Tiers

Add any Ollama model or OpenAI-compatible endpoint:

```yaml
tiers:
  # ...existing tiers...
  remote:
    model: "llama3.1:70b"
    endpoint: "http://your-gpu-server:11434"
    type: ollama

cascade_order: [fast, primary, heavy, remote]
```

### macOS with Apple Silicon

Replace the `heavy` tier with MLX:

```yaml
  heavy:
    model: "mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit"
    endpoint: "http://localhost:8080"
    type: openai
```

## Architecture

```
┌──────────────────────────────────────────────────┐
│                  Claude Code                      │
│                                                   │
│  UserPromptSubmit ──► localllm compress            │
│  (every prompt > 500 tokens)                       │
│                                                   │
│  PreCompact ──► localllm compress                  │
│  (before context window compression)              │
└──────────────┬────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────┐
│             localllm (Python)                     │
│                                                   │
│  safety check ──► too short? ──► pass through     │
│       │                                           │
│       ▼                                           │
│  tier cascade: fast → primary → heavy → raw       │
│                                                   │
│  Health check (cached 30s) before each tier       │
│  think: false on Ollama (30x speedup)             │
│  Passthrough if all tiers fail (never blocks)     │
└──────────────────────────────────────────────────┘
```

## Cost Impact

Real numbers from production usage:

| Strategy | Savings |
|----------|---------|
| Prompt compression (automatic) | 20-30% fewer input tokens |
| Retrospective → automate deterministic work | 25-35% of interactions eliminated |
| Retrospective → offload to local LLM | 15-25% more moved off Claude |
| **Combined** | **50-60% reduction in Claude spend** |

## Testing

```bash
# Unit tests (no external services needed) — 48 tests
pytest tests/ -v -k "not integration"

# Integration tests (requires Ollama running)
pytest tests/ -v

# Quick smoke test
python -m localllm.cli classify "hello world"
```

## License

MIT
