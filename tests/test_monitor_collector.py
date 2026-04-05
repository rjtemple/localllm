"""Tests for the monitor collector layer."""

import json
import tempfile
from datetime import datetime
from pathlib import Path

from localllm.monitor.collector import parse_session_lines, SessionFileTailer
from localllm.monitor.store import Store


def test_parse_simple_interaction():
    now = datetime.now().isoformat()
    lines = [
        json.dumps({"type": "user", "timestamp": now, "sessionId": "s1",
                     "message": {"content": "check git status"}}),
        json.dumps({"type": "assistant", "timestamp": now, "sessionId": "s1",
                     "message": {"content": [
                         {"type": "tool_use", "name": "Bash",
                          "input": {"command": "git status"}}
                     ]}}),
    ]
    events = parse_session_lines(lines, "test.jsonl")
    assert len(events) == 1
    assert events[0].bucket == "deterministic"
    assert events[0].tool_calls == ["Bash"]
    assert events[0].bash_commands == ["git status"]


def test_parse_multiple_interactions():
    now = datetime.now().isoformat()
    lines = [
        json.dumps({"type": "user", "timestamp": now, "sessionId": "s1",
                     "message": {"content": "check git status"}}),
        json.dumps({"type": "assistant", "timestamp": now, "sessionId": "s1",
                     "message": {"content": [
                         {"type": "tool_use", "name": "Bash",
                          "input": {"command": "git status"}}
                     ]}}),
        json.dumps({"type": "user", "timestamp": now, "sessionId": "s1",
                     "message": {"content": "summarize the output for me please"}}),
    ]
    events = parse_session_lines(lines, "test.jsonl")
    assert len(events) == 2
    assert events[0].bucket == "deterministic"
    assert events[1].bucket == "local_llm"


def test_parse_skips_invalid_json():
    lines = [
        "not json at all",
        json.dumps({"type": "user", "timestamp": "2026-04-05T10:00:00",
                     "sessionId": "s1", "message": {"content": "hello"}}),
    ]
    events = parse_session_lines(lines, "test.jsonl")
    assert len(events) == 1


def test_backfill_creates_events():
    tmpdir = tempfile.mkdtemp()
    store = Store(db_path=Path(tmpdir) / "test.db")

    # Create a fake Claude session structure
    claude_dir = Path(tmpdir) / "claude"
    project_dir = claude_dir / "projects" / "test-project"
    project_dir.mkdir(parents=True)

    now = datetime.now().isoformat()
    session_file = project_dir / "session-1.jsonl"
    with open(session_file, "w") as f:
        f.write(json.dumps({"type": "user", "timestamp": now, "sessionId": "s1",
                             "message": {"content": "check git status"}}) + "\n")
        f.write(json.dumps({"type": "assistant", "timestamp": now, "sessionId": "s1",
                             "message": {"content": [
                                 {"type": "tool_use", "name": "Bash",
                                  "input": {"command": "git status"}}
                             ]}}) + "\n")

    tailer = SessionFileTailer(store, claude_dir=claude_dir)
    tailer.backfill(days=30)

    events = store.query_events()
    assert len(events) == 1
    assert events[0]["bucket"] == "deterministic"

    # Second backfill should not duplicate
    tailer.backfill(days=30)
    events = store.query_events()
    assert len(events) == 1

    store.close()
