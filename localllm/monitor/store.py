"""Storage layer — SQLite-backed persistence for monitor events and incidents."""

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

DEFAULT_DB_PATH = Path.home() / ".local" / "share" / "localllm" / "monitor.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp         TEXT NOT NULL,
    session_id        TEXT NOT NULL,
    event_type        TEXT NOT NULL,
    source            TEXT NOT NULL,
    user_text         TEXT,
    tool_calls        TEXT,
    bash_commands     TEXT,
    input_tokens      INTEGER DEFAULT 0,
    output_tokens     INTEGER DEFAULT 0,
    tier_used         TEXT,
    compression_ratio REAL,
    cascade_latency_ms INTEGER,
    safety_bypassed   INTEGER DEFAULT 0,
    bucket            TEXT NOT NULL,
    cost_estimate     REAL DEFAULT 0.0,
    offloaded         INTEGER DEFAULT 0,
    offload_reason    TEXT,
    -- v2: actual API usage fields
    actual_input_tokens     INTEGER DEFAULT 0,
    actual_output_tokens    INTEGER DEFAULT 0,
    cache_read_tokens       INTEGER DEFAULT 0,
    cache_create_tokens     INTEGER DEFAULT 0,
    model                   TEXT DEFAULT '',
    tool_call_count         INTEGER DEFAULT 0,
    has_agent_calls         INTEGER DEFAULT 0,
    actual_cost             REAL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS incidents (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp         TEXT NOT NULL,
    incident_type     TEXT NOT NULL,
    severity          TEXT NOT NULL,
    description       TEXT,
    session_id        TEXT,
    resolved          INTEGER DEFAULT 0,
    resolved_at       TEXT
);

CREATE TABLE IF NOT EXISTS file_positions (
    file_path         TEXT PRIMARY KEY,
    byte_offset       INTEGER NOT NULL,
    last_modified     REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
CREATE INDEX IF NOT EXISTS idx_events_bucket ON events(bucket);
CREATE INDEX IF NOT EXISTS idx_incidents_timestamp ON incidents(timestamp);
"""


@dataclass
class MonitorEvent:
    timestamp: str
    session_id: str
    event_type: str  # prompt, tool_use, compression, bypass
    source: str  # session_file, hook
    bucket: str  # trivial, simple, moderate, complex
    user_text: str = ""
    tool_calls: list[str] = field(default_factory=list)
    bash_commands: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    tier_used: str | None = None
    compression_ratio: float | None = None
    cascade_latency_ms: int | None = None
    safety_bypassed: bool = False
    cost_estimate: float = 0.0
    offloaded: bool = False
    offload_reason: str = ""
    # v2: actual API usage
    actual_input_tokens: int = 0
    actual_output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_create_tokens: int = 0
    model: str = ""
    tool_call_count: int = 0
    has_agent_calls: bool = False
    actual_cost: float = 0.0


@dataclass
class Incident:
    timestamp: str
    incident_type: str  # token_explosion, cascade_failure, cost_spike, loop_suspect
    severity: str  # warn, critical
    description: str = ""
    session_id: str = ""
    resolved: bool = False
    resolved_at: str | None = None
    id: int | None = None


class Store:
    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._migrate_v2()

    def _migrate_v2(self):
        """Add v2 columns if they don't exist (safe to run multiple times)."""
        existing = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(events)").fetchall()
        }
        new_cols = [
            ("actual_input_tokens", "INTEGER DEFAULT 0"),
            ("actual_output_tokens", "INTEGER DEFAULT 0"),
            ("cache_read_tokens", "INTEGER DEFAULT 0"),
            ("cache_create_tokens", "INTEGER DEFAULT 0"),
            ("model", "TEXT DEFAULT ''"),
            ("tool_call_count", "INTEGER DEFAULT 0"),
            ("has_agent_calls", "INTEGER DEFAULT 0"),
            ("actual_cost", "REAL DEFAULT 0.0"),
        ]
        for col_name, col_type in new_cols:
            if col_name not in existing:
                self._conn.execute(f"ALTER TABLE events ADD COLUMN {col_name} {col_type}")
        self._conn.commit()

    def clear_events(self):
        """Drop all events and file positions (for rebackfill)."""
        self._conn.execute("DELETE FROM events")
        self._conn.execute("DELETE FROM file_positions")
        self._conn.commit()

    def close(self):
        self._conn.close()

    # ── Events ────────────────────────��─────────────────────────────

    def insert_event(self, event: MonitorEvent) -> int:
        cur = self._conn.execute(
            """INSERT INTO events
               (timestamp, session_id, event_type, source, user_text,
                tool_calls, bash_commands, input_tokens, output_tokens,
                tier_used, compression_ratio, cascade_latency_ms,
                safety_bypassed, bucket, cost_estimate, offloaded, offload_reason,
                actual_input_tokens, actual_output_tokens, cache_read_tokens,
                cache_create_tokens, model, tool_call_count, has_agent_calls,
                actual_cost)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                event.timestamp,
                event.session_id,
                event.event_type,
                event.source,
                event.user_text,
                json.dumps(event.tool_calls),
                json.dumps(event.bash_commands),
                event.input_tokens,
                event.output_tokens,
                event.tier_used,
                event.compression_ratio,
                event.cascade_latency_ms,
                int(event.safety_bypassed),
                event.bucket,
                event.cost_estimate,
                int(event.offloaded),
                event.offload_reason,
                event.actual_input_tokens,
                event.actual_output_tokens,
                event.cache_read_tokens,
                event.cache_create_tokens,
                event.model,
                event.tool_call_count,
                int(event.has_agent_calls),
                event.actual_cost,
            ),
        )
        self._conn.commit()
        return cur.lastrowid

    def query_events(
        self,
        start: str | None = None,
        end: str | None = None,
        bucket: str | None = None,
        session_id: str | None = None,
        limit: int = 1000,
    ) -> list[dict]:
        clauses = []
        params: list = []
        if start:
            clauses.append("timestamp >= ?")
            params.append(start)
        if end:
            clauses.append("timestamp <= ?")
            params.append(end)
        if bucket:
            clauses.append("bucket = ?")
            params.append(bucket)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM events {where} ORDER BY timestamp DESC LIMIT ?",
            params + [limit],
        ).fetchall()
        return [dict(r) for r in rows]

    def get_summary(self, start: str, end: str) -> dict:
        row = self._conn.execute(
            """SELECT
                 COUNT(*) as total_requests,
                 COALESCE(SUM(actual_input_tokens), 0) as total_input_tokens,
                 COALESCE(SUM(actual_output_tokens), 0) as total_output_tokens,
                 COALESCE(SUM(cache_read_tokens), 0) as total_cache_read_tokens,
                 COALESCE(SUM(actual_cost), 0.0) as total_cost,
                 SUM(CASE WHEN tier_used IS NOT NULL AND tier_used != 'passthrough'
                     THEN 1 ELSE 0 END) as compressions,
                 AVG(CASE WHEN compression_ratio IS NOT NULL
                     THEN compression_ratio END) as avg_compression_ratio
               FROM events
               WHERE timestamp >= ? AND timestamp <= ?""",
            (start, end),
        ).fetchone()
        result = dict(row)

        # Bucket breakdown
        buckets = self._conn.execute(
            """SELECT bucket,
                 COUNT(*) as count,
                 COALESCE(SUM(actual_input_tokens), 0) as input_tokens,
                 COALESCE(SUM(actual_output_tokens), 0) as output_tokens,
                 COALESCE(SUM(actual_cost), 0.0) as cost
               FROM events
               WHERE timestamp >= ? AND timestamp <= ?
               GROUP BY bucket""",
            (start, end),
        ).fetchall()
        result["buckets"] = {r["bucket"]: dict(r) for r in buckets}

        # Savings estimate: cost of trivial + simple buckets (could be handled cheaper)
        savings = sum(
            r["cost"]
            for r in buckets
            if r["bucket"] in ("trivial", "simple")
        )
        result["savings_estimate"] = savings
        return result

    def get_timeseries(
        self, start: str, end: str, interval: str = "hour"
    ) -> list[dict]:
        if interval == "hour":
            group_expr = "strftime('%Y-%m-%dT%H:00:00', timestamp)"
        elif interval == "day":
            group_expr = "strftime('%Y-%m-%d', timestamp)"
        else:
            group_expr = "strftime('%Y-%m-%dT%H:00:00', timestamp)"

        rows = self._conn.execute(
            f"""SELECT
                 {group_expr} as ts,
                 COUNT(*) as requests,
                 COALESCE(SUM(actual_input_tokens), 0) as input_tokens,
                 COALESCE(SUM(actual_output_tokens), 0) as output_tokens,
                 COALESCE(SUM(actual_cost), 0.0) as cost,
                 COALESCE(SUM(CASE WHEN bucket IN ('trivial','simple')
                     THEN actual_cost ELSE 0 END), 0.0) as offloadable
               FROM events
               WHERE timestamp >= ? AND timestamp <= ?
               GROUP BY ts
               ORDER BY ts""",
            (start, end),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_sessions(self, start: str, end: str) -> list[dict]:
        rows = self._conn.execute(
            """SELECT
                 session_id,
                 MIN(timestamp) as start,
                 MAX(timestamp) as end,
                 SUM(CASE WHEN bucket != 'noise' THEN 1 ELSE 0 END) as interactions,
                 COALESCE(SUM(actual_cost), 0.0) as cost,
                 (SELECT bucket FROM events e2
                  WHERE e2.session_id = events.session_id
                    AND e2.bucket != 'noise'
                  GROUP BY bucket ORDER BY COUNT(*) DESC LIMIT 1) as top_bucket
               FROM events
               WHERE timestamp >= ? AND timestamp <= ?
                 AND session_id != ''
               GROUP BY session_id
               ORDER BY start DESC""",
            (start, end),
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Incidents ───────────────────────────────────────────────────

    def insert_incident(self, incident: Incident) -> int:
        cur = self._conn.execute(
            """INSERT INTO incidents
               (timestamp, incident_type, severity, description, session_id, resolved)
               VALUES (?,?,?,?,?,?)""",
            (
                incident.timestamp,
                incident.incident_type,
                incident.severity,
                incident.description,
                incident.session_id,
                int(incident.resolved),
            ),
        )
        self._conn.commit()
        return cur.lastrowid

    def query_incidents(
        self, status: str = "open", limit: int = 50
    ) -> list[dict]:
        if status == "open":
            where = "WHERE resolved = 0"
        elif status == "resolved":
            where = "WHERE resolved = 1"
        else:
            where = ""
        rows = self._conn.execute(
            f"SELECT * FROM incidents {where} ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def resolve_incident(self, incident_id: int) -> bool:
        now = datetime.now().isoformat()
        cur = self._conn.execute(
            "UPDATE incidents SET resolved = 1, resolved_at = ? WHERE id = ?",
            (now, incident_id),
        )
        self._conn.commit()
        return cur.rowcount > 0

    # ── File Positions ───────────────────────────────���──────────────

    def get_file_position(self, file_path: str) -> int:
        row = self._conn.execute(
            "SELECT byte_offset FROM file_positions WHERE file_path = ?",
            (file_path,),
        ).fetchone()
        return row["byte_offset"] if row else 0

    def set_file_position(self, file_path: str, offset: int, mtime: float):
        self._conn.execute(
            """INSERT INTO file_positions (file_path, byte_offset, last_modified)
               VALUES (?, ?, ?)
               ON CONFLICT(file_path) DO UPDATE SET
                 byte_offset = excluded.byte_offset,
                 last_modified = excluded.last_modified""",
            (file_path, offset, mtime),
        )
        self._conn.commit()
