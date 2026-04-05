# LocalLLM Monitor — Design Document

**Date**: 2026-04-05
**Status**: Approved
**Location**: `localllm/monitor/` inside localllm-standalone

## Overview

A local, real-time dashboard for monitoring Claude Code usage, LocalLLM savings, and detecting anomalies. Ships as `localllm monitor` — a single command that starts a FastAPI server, opens a browser, and shows live + historical data.

Inspired by Rheonic (rheonic.dev) but local-first, free, and LocalLLM-aware. Architectured with clean layer boundaries so each component can be extracted into a hosted paid product later.

## Architecture: Layered with Clean Interfaces

Single process, six internal layers. Each layer only communicates through defined interfaces.

```
┌─────────────────────────────────────────┐
│  Collector layer    (file tailer + hook) │  ← reads data
│  Storage layer      (SQLite + models)    │  ← persists data
│  Analysis layer     (detectors + retro)  │  ← classifies data
│  API layer          (FastAPI endpoints)  │  ← serves data
│  Dashboard          (single HTML bundle) │  ← renders data
│  CLI                (click command)      │  ← launches everything
└─────────────────────────────────────────┘
```

Monetization path: extract API + Storage into a hosted backend, dashboard becomes the client, add auth middleware + Stripe. Each layer lifts out without rewriting the others.

## Layer 1: Collector

Two data sources feeding a unified event stream.

### Session File Tailer

- Polls `~/.claude/projects/*/` for JSONL changes on a configurable interval (default 5s)
- Tracks file byte positions in SQLite (`file_positions` table) — survives restarts
- Parses each new line using the same logic as the retrospective analyzer: user text, tool calls, bash commands, token estimates, timestamps, session IDs
- On first run, backfills from existing session files (configurable, default 90 days)
- Classifies each interaction into buckets (deterministic/local_llm/claude) at ingest time using the retrospective's `_classify_interaction` logic

### Hook Sidecar

Minimal addition to the existing `localllm-preprocess.sh` — after compression, fire-and-forget POST to `localhost:{port}/api/v1/ingest` with localllm-specific data the session files don't capture:

- Which tier handled it (fast/primary/heavy/passthrough)
- Compression ratio (original tokens → compressed tokens)
- Cascade latency (ms)
- Whether safety bypass triggered

If the monitor server isn't running, the POST silently fails (1s timeout, backgrounded). Zero impact on existing hook behavior. No new hook registration needed.

### Unified Event Model

```python
@dataclass
class MonitorEvent:
    timestamp: datetime
    session_id: str
    event_type: str            # "prompt", "tool_use", "compression", "bypass"
    source: str                # "session_file" | "hook"
    user_text: str | None
    tool_calls: list[str]
    estimated_input_tokens: int
    estimated_output_tokens: int
    tier_used: str | None              # from hook only
    compression_ratio: float | None    # from hook only
    cascade_latency_ms: int | None     # from hook only
    safety_bypassed: bool
    bucket: str                # deterministic, local_llm, claude
```

## Layer 2: Storage

SQLite — single file at `~/.local/share/localllm/monitor.db`.

### Schema

```sql
events (
    id                INTEGER PRIMARY KEY,
    timestamp         TEXT NOT NULL,          -- ISO 8601
    session_id        TEXT NOT NULL,
    event_type        TEXT NOT NULL,          -- prompt, tool_use, compression, bypass
    source            TEXT NOT NULL,          -- session_file, hook
    user_text         TEXT,
    tool_calls        TEXT,                   -- JSON array
    bash_commands     TEXT,                   -- JSON array
    input_tokens      INTEGER DEFAULT 0,
    output_tokens     INTEGER DEFAULT 0,
    tier_used         TEXT,                   -- fast, primary, heavy, passthrough, NULL
    compression_ratio REAL,
    cascade_latency_ms INTEGER,
    safety_bypassed   INTEGER DEFAULT 0,
    bucket            TEXT NOT NULL,          -- deterministic, local_llm, claude
    cost_estimate     REAL DEFAULT 0.0       -- USD
)

incidents (
    id                INTEGER PRIMARY KEY,
    timestamp         TEXT NOT NULL,
    incident_type     TEXT NOT NULL,          -- token_explosion, cascade_failure, cost_spike, loop_suspect
    severity          TEXT NOT NULL,          -- warn, critical
    description       TEXT,
    session_id        TEXT,
    resolved          INTEGER DEFAULT 0,
    resolved_at       TEXT
)

file_positions (
    file_path         TEXT PRIMARY KEY,
    byte_offset       INTEGER NOT NULL,
    last_modified     REAL NOT NULL
)
```

Indexes on `events(timestamp)`, `events(session_id)`, `events(bucket)`.

### Store Interface

```python
class Store:
    insert_event(event: MonitorEvent)
    query_events(start, end, bucket=None) -> list[Event]
    get_summary(start, end) -> dict           # aggregated totals
    insert_incident(...)
    query_incidents(status, limit) -> list[Incident]
    get_file_position(path) -> int
    set_file_position(path, offset)
```

Swapping SQLite for Postgres means replacing this one class.

## Layer 3: Analysis

Runs on a timer (every 30s) against recent data in SQLite. Each detector is a standalone function with a common signature:

```python
def detect_*(store: Store, window: timedelta) -> list[Incident]
```

### Detectors

**Token explosion** — single prompt's input_tokens exceeds 3x the rolling 1-hour average → `warn`. 5x → `critical`. Requires 10+ interactions in the window for a valid baseline.

**Loop suspect** — 3+ identical tool call sequences (same ordered tool names) within a 2-minute window in the same session.

**Cascade failure** — >50% of compression attempts in the last hour resulted in `tier=passthrough`.

**Cost spike** — current hour's estimated cost exceeds 3x the same-hour average over the last 7 days. No alert until 3+ days of data.

### Extensibility

Register new detectors by writing a function with the `detect_*` signature and adding it to a registry list. Paid tiers get more detectors; free tier gets the basics.

Classification logic is shared with the retrospective analyzer — single source of truth for bucket assignment.

## Layer 4: API

FastAPI with versioned endpoints (`/api/v1/`). No auth for local use — auth middleware slots in at this layer for hosted product.

### REST Endpoints

```
GET  /api/v1/metrics/realtime?window=1h
     → { requests, tokens_in, tokens_out, cost_estimate,
         compressions, avg_compression_ratio, savings_estimate }

GET  /api/v1/metrics/buckets?start=...&end=...
     → { deterministic: {count, tokens, cost},
         local_llm: {count, tokens, cost},
         claude: {count, tokens, cost} }

GET  /api/v1/metrics/timeseries?start=...&end=...&interval=1h
     → [ {timestamp, requests, tokens, cost, savings}, ... ]

GET  /api/v1/cascade/health
     → { fast: {healthy, model, last_latency_ms},
         primary: {...}, heavy: {...} }

GET  /api/v1/incidents?status=open&limit=50
     → [ {id, timestamp, type, severity, description, resolved}, ... ]

POST /api/v1/incidents/{id}/resolve
     → { resolved: true }

GET  /api/v1/sessions?start=...&end=...
     → [ {session_id, start, end, interactions, cost, top_bucket}, ... ]

GET  /api/v1/sessions/{session_id}
     → { events: [...], summary: {buckets, cost, savings} }

POST /api/v1/ingest
     → (hook sidecar endpoint, accepts MonitorEvent JSON)

GET  /api/v1/retrospective?days=30
     → (same data as CLI retrospective, JSON format)
```

### Server-Sent Events

```
GET  /api/v1/stream
     → SSE: new events, incidents, metric snapshots pushed every 5s
```

Dashboard connects on load for real-time updates. REST endpoints handle historical lookback. For hosted product, SSE becomes WebSocket; REST stays the same.

## Layer 5: Dashboard

Single HTML file with embedded CSS and JS. No build step, no npm, no framework. Served by FastAPI at `/`.

### Layout

```
┌─────────────────────────────────┬──────────────────────┐
│  Live Stats                     │  Cascade Health      │
│  requests/min, tokens, cost,    │  tier status lights   │
│  savings ticker                 │  latency per tier     │
├─────────────────────────────────┼──────────────────────┤
│  Bucket Breakdown               │  Incident Feed       │
│  donut + bar chart, time        │  scrolling log       │
│  window selector, drill into    │  severity colored    │
│  sessions & patterns            │  resolve button      │
├─────────────────────────────────┴──────────────────────┤
│  Timeline                                              │
│  tokens/cost/savings over time, zoomable               │
│  click a point → session detail                        │
└────────────────────────────────────────────────────────┘
```

### Behavior

- **Live stats**: SSE stream, updates every 5s. Running totals for current session + today. Green/red deltas for cost vs savings.
- **Cascade health**: polls every 30s. Green/yellow/red dots per tier. Model name + last latency.
- **Bucket breakdown**: donut chart + counts. Time window selector (today, 7d, 30d, custom). Click bucket → top patterns. Click session → event detail.
- **Incident feed**: most recent, color-coded by severity. Expand for details. Resolve button.
- **Timeline**: line chart, auto-scaling interval (hourly for 1d, daily for 30d). Click data point → session detail.
- **Global time selector**: top of page, applies to all panels. Defaults to "today". Bookmarkable URLs: `?start=2026-04-01&end=2026-04-05`.

### Tech

- Inline SVG charts (no chart library dependency)
- Dark theme (terminal aesthetic)
- Greens = savings, reds = cost/incidents, blues = informational
- Data-dense, minimal chrome

## Layer 6: CLI

### Commands

```bash
localllm monitor [--port 8741] [--no-open] [--backfill-days 90]
```

- Starts FastAPI server on specified port (default 8741)
- First run: backfills from existing session files (default 90 days)
- Opens browser automatically (`open` on macOS, `xdg-open` on Linux)
- `--no-open` suppresses browser launch
- Runs in foreground, clean ctrl-C shutdown
- Prints: `LocalLLM Monitor → http://localhost:8741`

### Daemon Mode

```bash
localllm monitor --daemon
localllm monitor --stop
localllm monitor --status
```

- PID file: `~/.local/share/localllm/monitor.pid`
- Log file: `~/.local/share/localllm/monitor.log`
- Status shows: running/stopped, uptime, DB size

## Dependencies

Added to `requirements.txt`:

```
fastapi>=0.110
uvicorn>=0.29
```

SQLite is stdlib. No other new dependencies.

## Hook Modification

Minimal change to existing `localllm-preprocess.sh` — append after compression:

```bash
curl -s -m 1 -X POST "http://localhost:8741/api/v1/ingest" \
  -H "Content-Type: application/json" \
  -d "$EVENT_JSON" &>/dev/null &
```

No new hook. No new settings.json entry. Fire-and-forget.

## Data Flow

```
Claude Code sessions (~/.claude/projects/*/*.jsonl)
    │
    ├──→ Session file tailer (polls 5s)
    │        │
    │        ├──→ Parse JSONL line
    │        ├──→ Classify bucket (reuse retrospective logic)
    │        └──→ Store.insert_event()
    │
LocalLLM preprocess hook
    │
    └──→ POST /api/v1/ingest (fire-and-forget)
             │
             └──→ Store.insert_event()

SQLite (monitor.db)
    │
    ├──→ Analysis detectors (every 30s) → incidents
    ├──→ REST API (on request) → JSON
    ├──→ SSE stream (every 5s) → live updates
    └──→ Dashboard (in browser) → visualization
```

## Monetization Path

Each layer has a clean extraction point:

| Layer | Local (free) | Hosted (paid) |
|-------|-------------|---------------|
| Collector | File tailer + hook POST | SDK instrumentation (like Rheonic) |
| Storage | SQLite | Postgres + per-tenant isolation |
| Analysis | Same detectors | More detectors on paid tiers |
| API | No auth | Auth middleware + API keys + rate limits |
| Dashboard | Local HTML | Hosted SPA, same API contract |
| CLI | `localllm monitor` | SDK + hosted dashboard URL |

Add Stripe billing at the API layer. Free tier = basic detectors + 7 day retention. Paid = all detectors + unlimited retention + alerts (webhook/email/Slack).
