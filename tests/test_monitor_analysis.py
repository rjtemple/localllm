"""Tests for the monitor analysis layer."""

import tempfile
from datetime import datetime
from pathlib import Path

from localllm.monitor.store import MonitorEvent, Store
from localllm.monitor.analysis import (
    detect_token_explosion,
    detect_loop_suspect,
    detect_cascade_failure,
)


def _make_store():
    tmpdir = tempfile.mkdtemp()
    return Store(db_path=Path(tmpdir) / "test.db")


def test_token_explosion_detects_spike():
    store = _make_store()
    now = datetime.now().isoformat()

    # Insert 15 normal events
    for i in range(15):
        store.insert_event(MonitorEvent(
            timestamp=now, session_id="s1", event_type="prompt",
            source="session_file", bucket="claude", input_tokens=100,
        ))

    # Insert one massive event
    store.insert_event(MonitorEvent(
        timestamp=now, session_id="s1", event_type="prompt",
        source="session_file", bucket="claude", input_tokens=1000,
    ))

    incidents = detect_token_explosion(store)
    assert len(incidents) >= 1
    assert incidents[0].incident_type == "token_explosion"
    store.close()


def test_token_explosion_ignores_small_windows():
    store = _make_store()
    now = datetime.now().isoformat()

    # Only 5 events (below the 10-event minimum)
    for i in range(5):
        store.insert_event(MonitorEvent(
            timestamp=now, session_id="s1", event_type="prompt",
            source="session_file", bucket="claude", input_tokens=100,
        ))

    incidents = detect_token_explosion(store)
    assert len(incidents) == 0
    store.close()


def test_loop_suspect_detects_repeats():
    store = _make_store()
    now = datetime.now().isoformat()

    # Same tool sequence 4 times
    for i in range(4):
        store.insert_event(MonitorEvent(
            timestamp=now, session_id="s1", event_type="prompt",
            source="session_file", bucket="claude",
            tool_calls=["Read", "Edit", "Bash"],
            input_tokens=100,
        ))

    incidents = detect_loop_suspect(store)
    assert len(incidents) >= 1
    assert incidents[0].incident_type == "loop_suspect"
    store.close()


def test_cascade_failure_detects_high_passthrough():
    store = _make_store()
    now = datetime.now().isoformat()

    # 6 out of 8 compressions are passthrough
    for i in range(6):
        store.insert_event(MonitorEvent(
            timestamp=now, session_id="s1", event_type="compression",
            source="hook", bucket="claude",
            tier_used="passthrough", input_tokens=500,
        ))
    for i in range(2):
        store.insert_event(MonitorEvent(
            timestamp=now, session_id="s1", event_type="compression",
            source="hook", bucket="claude",
            tier_used="fast", input_tokens=500,
        ))

    incidents = detect_cascade_failure(store)
    assert len(incidents) == 1
    assert "passthrough" in incidents[0].description
    store.close()


def test_cascade_failure_no_alert_when_healthy():
    store = _make_store()
    now = datetime.now().isoformat()

    # All compressions succeed
    for i in range(10):
        store.insert_event(MonitorEvent(
            timestamp=now, session_id="s1", event_type="compression",
            source="hook", bucket="claude",
            tier_used="fast", input_tokens=500,
        ))

    incidents = detect_cascade_failure(store)
    assert len(incidents) == 0
    store.close()
