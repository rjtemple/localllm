"""Collector layer — tails Claude Code session files and ingests events."""

import asyncio
import json
import logging
import os
from datetime import datetime
from pathlib import Path

from localllm.retrospective import (
    DETERMINISTIC_COMMANDS,
    DETERMINISTIC_TOOLS,
    LOCAL_LLM_PATTERNS,
    TOKEN_RATIO,
    COST_PER_1M_INPUT,
    COST_PER_1M_OUTPUT,
    _classify_interaction,
    Interaction,
)
from localllm.monitor.store import MonitorEvent, Store

logger = logging.getLogger(__name__)

DEFAULT_CLAUDE_DIR = Path.home() / ".claude"
POLL_INTERVAL = 5  # seconds


def _estimate_tokens(text: str) -> int:
    return int(len(text.split()) * TOKEN_RATIO)


def _estimate_cost(input_tokens: int, output_tokens: int, model: str = "default") -> float:
    cost = (input_tokens / 1_000_000) * COST_PER_1M_INPUT.get(model, 3.0)
    cost += (output_tokens / 1_000_000) * COST_PER_1M_OUTPUT.get(model, 15.0)
    return cost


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


def _parse_assistant_tools(msg: dict) -> tuple[list[str], list[str]]:
    tools = []
    bash_cmds = []
    content = msg.get("message", {}).get("content", [])
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                tool_name = block.get("name", "")
                tools.append(tool_name)
                if tool_name == "Bash":
                    cmd = block.get("input", {}).get("command", "")
                    if cmd:
                        bash_cmds.append(cmd)
    return tools, bash_cmds


def _classify_to_bucket(user_text: str, tool_calls: list[str], bash_commands: list[str], input_tokens: int) -> str:
    interaction = Interaction(
        timestamp="",
        session_id="",
        user_text=user_text,
        tool_calls=tool_calls,
        bash_commands=bash_commands,
        estimated_input_tokens=input_tokens,
    )
    return _classify_interaction(interaction)


def parse_session_lines(lines: list[str], session_file: str) -> list[MonitorEvent]:
    """Parse raw JSONL lines into MonitorEvents."""
    events = []
    current_user_text = ""
    current_tools: list[str] = []
    current_bash_cmds: list[str] = []
    current_ts = ""
    current_session = ""

    def flush():
        if not current_user_text:
            return
        input_tokens = _estimate_tokens(current_user_text)
        output_tokens = input_tokens * 2  # rough estimate
        bucket = _classify_to_bucket(current_user_text, current_tools, current_bash_cmds, input_tokens)
        cost = _estimate_cost(input_tokens, output_tokens)

        # Determine if this event was offloaded (local processing instead of Claude API)
        offloaded = bucket in ("deterministic", "local_llm")
        offload_reason = bucket if offloaded else ""

        events.append(MonitorEvent(
            timestamp=current_ts or datetime.now().isoformat(),
            session_id=current_session,
            event_type="prompt",
            source="session_file",
            bucket=bucket,
            user_text=current_user_text[:500],  # truncate for storage
            tool_calls=current_tools[:],
            bash_commands=current_bash_cmds[:],
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_estimate=cost,
            offloaded=offloaded,
            offload_reason=offload_reason,
        ))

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
            flush()
            current_user_text = _parse_user_text(msg)
            current_tools = []
            current_bash_cmds = []
            current_ts = timestamp
            current_session = session_id

        elif msg_type == "assistant":
            tools, cmds = _parse_assistant_tools(msg)
            current_tools.extend(tools)
            current_bash_cmds.extend(cmds)

    flush()
    return events


class SessionFileTailer:
    def __init__(self, store: Store, claude_dir: Path | None = None):
        self.store = store
        self.claude_dir = claude_dir or DEFAULT_CLAUDE_DIR
        self._running = False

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
                continue  # already processed

            try:
                with open(session_file) as f:
                    content = f.read()
                    lines = content.splitlines()
                    # Filter by cutoff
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

                    # Mark file as fully read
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
            return  # no new data

        try:
            with open(path) as f:
                f.seek(offset)
                new_content = f.read()
                new_lines = new_content.splitlines()
                events = parse_session_lines(new_lines, file_path)
                for event in events:
                    self.store.insert_event(event)

                self.store.set_file_position(file_path, stat.st_size, stat.st_mtime)
                if events:
                    logger.debug("Ingested %d events from %s", len(events), path.name)

        except (OSError, PermissionError) as e:
            logger.warning("Failed to read %s: %s", path, e)
