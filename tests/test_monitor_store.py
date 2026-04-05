"""Tests for the monitor storage layer."""

import tempfile
from pathlib import Path

from localllm.monitor.store import MonitorEvent, Incident, Store


def _make_store():
    tmpdir = tempfile.mkdtemp()
    return Store(db_path=Path(tmpdir) / "test.db")


def test_insert_and_query_event():
    store = _make_store()
    event = MonitorEvent(
        timestamp="2026-04-05T10:00:00",
        session_id="s1",
        event_type="prompt",
        source="session_file",
        bucket="claude",
        user_text="refactor the auth module",
        tool_calls=["Read", "Edit"],
        input_tokens=500,
        output_tokens=1000,
        cost_estimate=0.01,
    )
    event_id = store.insert_event(event)
    assert event_id > 0

    events = store.query_events()
    assert len(events) == 1
    assert events[0]["session_id"] == "s1"
    assert events[0]["bucket"] == "claude"
    store.close()


def test_query_events_with_filters():
    store = _make_store()
    for i, bucket in enumerate(["deterministic", "local_llm", "claude", "claude"]):
        store.insert_event(MonitorEvent(
            timestamp=f"2026-04-05T10:0{i}:00",
            session_id="s1",
            event_type="prompt",
            source="session_file",
            bucket=bucket,
            input_tokens=100,
        ))

    assert len(store.query_events(bucket="claude")) == 2
    assert len(store.query_events(bucket="deterministic")) == 1
    assert len(store.query_events(start="2026-04-05T10:02:00")) == 2
    store.close()


def test_get_summary():
    store = _make_store()
    store.insert_event(MonitorEvent(
        timestamp="2026-04-05T10:00:00",
        session_id="s1",
        event_type="prompt",
        source="session_file",
        bucket="deterministic",
        input_tokens=100,
        cost_estimate=0.01,
    ))
    store.insert_event(MonitorEvent(
        timestamp="2026-04-05T10:01:00",
        session_id="s1",
        event_type="prompt",
        source="session_file",
        bucket="claude",
        input_tokens=500,
        cost_estimate=0.05,
    ))

    summary = store.get_summary("2026-04-05T00:00:00", "2026-04-05T23:59:59")
    assert summary["total_requests"] == 2
    assert summary["total_input_tokens"] == 600
    assert abs(summary["total_cost"] - 0.06) < 1e-9
    assert "deterministic" in summary["buckets"]
    assert "claude" in summary["buckets"]
    assert summary["savings_estimate"] == 0.01
    store.close()


def test_get_timeseries():
    store = _make_store()
    for i in range(3):
        store.insert_event(MonitorEvent(
            timestamp=f"2026-04-05T10:0{i}:00",
            session_id="s1",
            event_type="prompt",
            source="session_file",
            bucket="claude",
            input_tokens=100,
            cost_estimate=0.01,
        ))

    ts = store.get_timeseries("2026-04-05T00:00:00", "2026-04-05T23:59:59", "hour")
    assert len(ts) == 1  # all in same hour
    assert ts[0]["requests"] == 3
    store.close()


def test_get_sessions():
    store = _make_store()
    store.insert_event(MonitorEvent(
        timestamp="2026-04-05T10:00:00",
        session_id="session-abc",
        event_type="prompt",
        source="session_file",
        bucket="claude",
        input_tokens=500,
        cost_estimate=0.05,
    ))
    store.insert_event(MonitorEvent(
        timestamp="2026-04-05T10:01:00",
        session_id="session-abc",
        event_type="prompt",
        source="session_file",
        bucket="claude",
        input_tokens=300,
        cost_estimate=0.03,
    ))

    sessions = store.get_sessions("2026-04-05T00:00:00", "2026-04-05T23:59:59")
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == "session-abc"
    assert sessions[0]["interactions"] == 2
    store.close()


def test_incidents():
    store = _make_store()
    inc = Incident(
        timestamp="2026-04-05T10:00:00",
        incident_type="token_explosion",
        severity="warn",
        description="Big prompt",
        session_id="s1",
    )
    inc_id = store.insert_incident(inc)
    assert inc_id > 0

    open_incidents = store.query_incidents(status="open")
    assert len(open_incidents) == 1

    store.resolve_incident(inc_id)
    open_incidents = store.query_incidents(status="open")
    assert len(open_incidents) == 0

    resolved = store.query_incidents(status="resolved")
    assert len(resolved) == 1
    assert resolved[0]["resolved_at"] is not None
    store.close()


def test_file_positions():
    store = _make_store()
    assert store.get_file_position("/test/file.jsonl") == 0

    store.set_file_position("/test/file.jsonl", 1024, 1234567890.0)
    assert store.get_file_position("/test/file.jsonl") == 1024

    store.set_file_position("/test/file.jsonl", 2048, 1234567891.0)
    assert store.get_file_position("/test/file.jsonl") == 2048
    store.close()
