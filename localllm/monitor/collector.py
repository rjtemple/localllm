"""Collector layer — tails Claude Code session files and ingests events."""

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from localllm.monitor.store import MonitorEvent, Store

logger = logging.getLogger(__name__)

DEFAULT_CLAUDE_DIR = Path.home() / ".claude"
POLL_INTERVAL = 5  # seconds

# ── Pricing (per 1M tokens, USD) ─────────────────────────────────────

PRICING = {
    "opus": {"input": 15.00, "output": 75.00, "cache_read": 1.50, "cache_create": 18.75},
    "sonnet": {"input": 3.00, "output": 15.00, "cache_read": 0.30, "cache_create": 3.75},
    "haiku": {"input": 0.80, "output": 4.00, "cache_read": 0.08, "cache_create": 1.00},
}
DEFAULT_PRICING = PRICING["sonnet"]


def _model_tier(model_str: str) -> str:
    m = model_str.lower()
    if "opus" in m:
        return "opus"
    if "haiku" in m:
        return "haiku"
    return "sonnet"


def _compute_cost(
    input_tokens: int,
    output_tokens: int,
    cache_read: int,
    cache_create: int,
    model: str,
) -> float:
    tier = _model_tier(model)
    p = PRICING.get(tier, DEFAULT_PRICING)
    cost = (
        (input_tokens / 1_000_000) * p["input"]
        + (output_tokens / 1_000_000) * p["output"]
        + (cache_read / 1_000_000) * p["cache_read"]
        + (cache_create / 1_000_000) * p["cache_create"]
    )
    return round(cost, 6)


# ── Classification ───────────────────────────────────────────────────

SIMPLE_BASH = re.compile(
    r"^(git\s+(status|log|diff|branch|show|blame|stash)|"
    r"ls|pwd|mkdir|wc|sort|uniq|cat\s|head\s|tail\s|"
    r"pip\s+(list|show)|npm\s+list|which|type|file\s)",
    re.IGNORECASE,
)

COMPLEX_TOOLS = {"Agent", "NotebookEdit", "EnterPlanMode"}


def classify_interaction(
    tool_calls: list[str],
    bash_commands: list[str],
    actual_output_tokens: int,
    actual_input_tokens: int,
    tool_call_count: int,
    has_agent: bool,
    user_text: str = "",
) -> str:
    """Classify based on what Claude *did* (tools, output size), not input text.

    Buckets:
      trivial  — pure lookups: 1-2 read/grep/glob calls, <300 output tokens,
                 AND only lookup tools with simple bash
      simple   — short answers: ≤3 tool calls, <800 output tokens, no edits
      moderate — focused tasks: multi-tool but bounded work
      complex  — deep reasoning: agent calls, 8+ tools, or 3000+ output tokens
    """
    if not user_text.strip() and actual_output_tokens < 200:
        return "noise"

    if has_agent:
        return "complex"

    has_complex_tool = bool(set(tool_calls) & COMPLEX_TOOLS)
    if has_complex_tool:
        return "complex"

    all_bash_trivial = all(
        SIMPLE_BASH.match(cmd.strip())
        for cmd in bash_commands
        if cmd.strip()
    ) if bash_commands else True

    lookup_tools = {"Read", "Glob", "Grep"}
    edit_tools = {"Edit", "Write"}
    unique_tools = set(tool_calls)

    if (
        tool_call_count >= 1
        and tool_call_count <= 2
        and unique_tools <= (lookup_tools | {"Bash"})
        and all_bash_trivial
        and actual_output_tokens < 300
    ):
        return "trivial"

    if (
        tool_call_count <= 3
        and actual_output_tokens < 800
        and not (unique_tools & edit_tools)
        and all_bash_trivial
    ):
        return "simple"

    if (
        tool_call_count >= 8
        or actual_output_tokens >= 3000
    ):
        return "complex"

    return "moderate"


# ── Parsing helpers ──────────────────────────────────────────────────

def _is_tool_result(msg: dict) -> bool:
    """Check if a 'user' message is actually a tool-result return, not real user input."""
    content = msg.get("message", {})
    if isinstance(content, dict):
        c = content.get("content", "")
        if isinstance(c, list):
            return all(
                isinstance(b, dict) and b.get("type") == "tool_result"
                for b in c
                if isinstance(b, dict)
            )
    return False


def _parse_user_text(msg: dict) -> str:
    content = msg.get("message", {})
    if isinstance(content, dict):
        text = content.get("content", "")
        if isinstance(text, list):
            return " ".join(
                block.get("text", "")
                for block in text
                if isinstance(block, dict) and block.get("type") == "text"
            )
        return str(text)
    elif isinstance(content, str):
        return content
    return str(content)


def _parse_assistant_msg(msg: dict) -> dict:
    tools = []
    bash_cmds = []
    has_agent = False
    assistant_msg = msg.get("message", {})
    content = assistant_msg.get("content", [])

    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                tool_name = block.get("name", "")
                tools.append(tool_name)
                if tool_name == "Agent":
                    has_agent = True
                if tool_name == "Bash":
                    cmd = block.get("input", {}).get("command", "")
                    if cmd:
                        bash_cmds.append(cmd)

    usage = assistant_msg.get("usage", {})
    model = assistant_msg.get("model", "")
    if model == "<synthetic>":
        model = ""

    return {
        "tools": tools,
        "bash_cmds": bash_cmds,
        "has_agent": has_agent,
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "cache_read": usage.get("cache_read_input_tokens", 0),
        "cache_create": usage.get("cache_creation_input_tokens", 0),
        "model": model,
    }


# ── Per-file turn accumulator ────────────────────────────────────────

@dataclass
class PendingTurn:
    """Accumulates a single user→assistant(s) turn across poll boundaries."""
    user_text: str = ""
    tools: list[str] = field(default_factory=list)
    bash_cmds: list[str] = field(default_factory=list)
    ts: str = ""
    session_id: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_create: int = 0
    model: str = ""
    has_agent: bool = False
    has_user: bool = False       # got a user message
    has_response: bool = False   # got at least one assistant message with usage

    def add_assistant(self, parsed: dict):
        self.tools.extend(parsed["tools"])
        self.bash_cmds.extend(parsed["bash_cmds"])
        if parsed["has_agent"]:
            self.has_agent = True
        self.input_tokens += parsed["input_tokens"]
        self.output_tokens += parsed["output_tokens"]
        self.cache_read += parsed["cache_read"]
        self.cache_create += parsed["cache_create"]
        if parsed["model"]:
            self.model = parsed["model"]
        if parsed["input_tokens"] or parsed["output_tokens"]:
            self.has_response = True

    def to_event(self) -> MonitorEvent | None:
        """Convert to a MonitorEvent if this turn has both user + response."""
        if not self.has_user and not self.has_response:
            return None

        tool_call_count = len(self.tools)
        bucket = classify_interaction(
            self.tools,
            self.bash_cmds,
            self.output_tokens,
            self.input_tokens,
            tool_call_count,
            self.has_agent,
            self.user_text,
        )
        cost = _compute_cost(
            self.input_tokens, self.output_tokens,
            self.cache_read, self.cache_create,
            self.model,
        )
        return MonitorEvent(
            timestamp=self.ts or datetime.now().isoformat(),
            session_id=self.session_id,
            event_type="prompt",
            source="session_file",
            bucket=bucket,
            user_text=self.user_text[:500],
            tool_calls=self.tools[:],
            bash_commands=self.bash_cmds[:],
            input_tokens=0,
            output_tokens=0,
            actual_input_tokens=self.input_tokens,
            actual_output_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read,
            cache_create_tokens=self.cache_create,
            model=self.model,
            tool_call_count=tool_call_count,
            has_agent_calls=self.has_agent,
            actual_cost=cost,
            cost_estimate=cost,
        )


def _build_event(turn: PendingTurn) -> MonitorEvent | None:
    """Finalize a pending turn into an event, only if it has real data."""
    return turn.to_event()


# ── Batch parsing (for backfill — reads complete files) ──────────────

def parse_session_lines(lines: list[str], session_file: str) -> list[MonitorEvent]:
    """Parse raw JSONL lines into MonitorEvents. Used for backfill of complete files."""
    events = []
    current = PendingTurn()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue

        msg_type = msg.get("type", "")
        timestamp = msg.get("timestamp", "")
        session_id = msg.get("sessionId", "")

        if msg_type == "user":
            if _is_tool_result(msg):
                # Tool result — continuation of current turn, not a new prompt
                continue
            # Real user message — flush previous turn
            event = _build_event(current)
            if event:
                events.append(event)
            # Start new turn
            current = PendingTurn(
                user_text=_parse_user_text(msg),
                ts=timestamp,
                session_id=session_id,
                has_user=True,
            )

        elif msg_type == "assistant":
            parsed = _parse_assistant_msg(msg)
            current.add_assistant(parsed)

    # Flush final turn
    event = _build_event(current)
    if event:
        events.append(event)

    return events


# ── Live tailer ──────────────────────────────────────────────────────

class SessionFileTailer:
    def __init__(self, store: Store, claude_dir: Path | None = None):
        self.store = store
        self.claude_dir = claude_dir or DEFAULT_CLAUDE_DIR
        self._running = False
        # Per-file pending turn state — survives across poll cycles
        self._pending: dict[str, PendingTurn] = {}

    def backfill(self, days: int = 90):
        """Parse all existing session files and ingest historical data."""
        from datetime import timedelta
        cutoff = datetime.now() - timedelta(days=days)
        projects_dir = self.claude_dir / "projects"
        if not projects_dir.exists():
            logger.info("No projects directory found at %s", projects_dir)
            return

        count = 0
        for session_file in sorted(projects_dir.rglob("*.jsonl")):
            if "subagents" in str(session_file):
                continue
            file_path = str(session_file)
            existing_offset = self.store.get_file_position(file_path)
            if existing_offset > 0:
                continue

            try:
                with open(session_file) as f:
                    content = f.read()
                    lines = content.splitlines()
                    filtered = []
                    for line in lines:
                        try:
                            msg = json.loads(line)
                            ts = msg.get("timestamp", "")
                            if ts:
                                msg_time = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                                if msg_time.replace(tzinfo=None) < cutoff:
                                    continue
                        except (json.JSONDecodeError, ValueError):
                            pass
                        filtered.append(line)

                    events = parse_session_lines(filtered, file_path)
                    for event in events:
                        self.store.insert_event(event)
                    count += len(events)

                    stat = session_file.stat()
                    self.store.set_file_position(file_path, stat.st_size, stat.st_mtime)

            except (OSError, PermissionError) as e:
                logger.warning("Failed to read %s: %s", session_file, e)

        logger.info("Backfill complete: %d events from existing sessions", count)

    async def run(self):
        """Poll for new session file content."""
        self._running = True
        projects_dir = self.claude_dir / "projects"
        logger.info("Tailing session files in %s (poll every %ds)", projects_dir, POLL_INTERVAL)

        while self._running:
            if projects_dir.exists():
                for session_file in projects_dir.rglob("*.jsonl"):
                    if "subagents" in str(session_file):
                        continue
                    self._check_file(session_file)
            await asyncio.sleep(POLL_INTERVAL)

    def stop(self):
        self._running = False

    def _check_file(self, path: Path):
        file_path = str(path)
        try:
            stat = path.stat()
        except OSError:
            return

        offset = self.store.get_file_position(file_path)
        if stat.st_size <= offset:
            return

        try:
            with open(path) as f:
                f.seek(offset)
                new_content = f.read()
                new_lines = new_content.splitlines()

                pending = self._pending.get(file_path, PendingTurn())
                events_to_insert = []

                for line in new_lines:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    msg_type = msg.get("type", "")
                    timestamp = msg.get("timestamp", "")
                    session_id = msg.get("sessionId", "")

                    if msg_type == "user":
                        if _is_tool_result(msg):
                            # Tool result — continuation, not a new prompt
                            continue
                        # New user message = previous turn is complete — flush it
                        if pending.has_user and pending.has_response:
                            event = _build_event(pending)
                            if event:
                                events_to_insert.append(event)
                        # Start new pending turn
                        pending = PendingTurn(
                            user_text=_parse_user_text(msg),
                            ts=timestamp,
                            session_id=session_id,
                            has_user=True,
                        )

                    elif msg_type == "assistant":
                        parsed = _parse_assistant_msg(msg)
                        pending.add_assistant(parsed)

                # Store pending state for next poll — do NOT flush here,
                # because the assistant may still be streaming more messages.
                self._pending[file_path] = pending

                for event in events_to_insert:
                    self.store.insert_event(event)

                self.store.set_file_position(file_path, stat.st_size, stat.st_mtime)
                if events_to_insert:
                    logger.debug("Ingested %d events from %s", len(events_to_insert), path.name)

        except (OSError, PermissionError) as e:
            logger.warning("Failed to read %s: %s", path, e)
