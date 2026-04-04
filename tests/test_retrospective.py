"""Tests for the retrospective analyzer."""

import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from localllm.retrospective import (
    Interaction,
    _classify_interaction,
    _estimate_tokens,
    analyze,
    format_report,
)


def test_estimate_tokens():
    text = "hello world this is a test"
    tokens = _estimate_tokens(text)
    assert tokens == int(6 * 0.75)


def test_classify_deterministic_file_ops():
    interaction = Interaction(
        timestamp="2026-04-01T10:00:00Z",
        session_id="test",
        user_text="find the config file",
        tool_calls=["Glob", "Read"],
        estimated_input_tokens=50,
    )
    assert _classify_interaction(interaction) == "deterministic"


def test_classify_deterministic_git():
    interaction = Interaction(
        timestamp="2026-04-01T10:00:00Z",
        session_id="test",
        user_text="check git status",
        tool_calls=["Bash"],
        bash_commands=["git status"],
        estimated_input_tokens=30,
    )
    assert _classify_interaction(interaction) == "deterministic"


def test_classify_local_llm_summarize():
    interaction = Interaction(
        timestamp="2026-04-01T10:00:00Z",
        session_id="test",
        user_text="summarize this meeting notes for me",
        tool_calls=[],
        estimated_input_tokens=200,
    )
    assert _classify_interaction(interaction) == "local_llm"


def test_classify_claude_required():
    interaction = Interaction(
        timestamp="2026-04-01T10:00:00Z",
        session_id="test",
        user_text="refactor the auth module to use JWT tokens and update all tests",
        tool_calls=["Read", "Grep", "Edit", "Bash", "Agent"],
        bash_commands=["pytest tests/ -v"],
        estimated_input_tokens=5000,
    )
    assert _classify_interaction(interaction) == "claude"


def test_analyze_empty_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        report = analyze(claude_dir=Path(tmpdir), days=30)
        assert report.total_interactions == 0
        assert report.sessions_analyzed == 0


def test_analyze_with_session_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        claude_dir = Path(tmpdir)
        project_dir = claude_dir / "projects" / "test-project"
        project_dir.mkdir(parents=True)

        # Write a minimal session file
        session_file = project_dir / "session-1.jsonl"
        now = datetime.now().isoformat()
        messages = [
            {"type": "user", "timestamp": now, "sessionId": "s1",
             "message": {"content": "check git status"}},
            {"type": "assistant", "timestamp": now, "sessionId": "s1",
             "message": {"content": [
                 {"type": "tool_use", "name": "Bash",
                  "input": {"command": "git status"}}
             ]}},
            {"type": "user", "timestamp": now, "sessionId": "s1",
             "message": {"content": "summarize the output"}},
        ]
        with open(session_file, "w") as f:
            for msg in messages:
                f.write(json.dumps(msg) + "\n")

        report = analyze(claude_dir=claude_dir, days=30)
        assert report.total_interactions == 2
        assert report.sessions_analyzed == 1


def test_format_report_no_interactions():
    from localllm.retrospective import RetrospectiveReport
    report = RetrospectiveReport(days_analyzed=7)
    output = format_report(report)
    assert "No interactions found" in output


def test_format_report_with_data():
    from localllm.retrospective import RetrospectiveReport
    from collections import Counter
    report = RetrospectiveReport(
        days_analyzed=30,
        sessions_analyzed=5,
        total_interactions=10,
        deterministic=[
            Interaction(timestamp="", session_id="", user_text="git status",
                        estimated_input_tokens=100)
        ] * 3,
        local_llm=[
            Interaction(timestamp="", session_id="", user_text="summarize",
                        estimated_input_tokens=200)
        ] * 4,
        claude_required=[
            Interaction(timestamp="", session_id="", user_text="refactor auth",
                        estimated_input_tokens=5000)
        ] * 3,
        deterministic_patterns=Counter({"git status": 3}),
        local_llm_patterns=Counter({"summarize text/output": 4}),
    )
    output = format_report(report)
    assert "BUCKET BREAKDOWN" in output
    assert "POTENTIAL MONTHLY SAVINGS" in output
    assert "git status" in output
    assert "summarize" in output
